# FOCE / FOCEI

> **Maturity: stable** — see [Feature Maturity](../maturity.llms.md) for what this means.

First-Order Conditional Estimation (FOCE) and its interaction variant (FOCEI) are the primary estimation methods in ferx-core. They use a two-level nested optimization to find maximum likelihood estimates of population parameters.

## Algorithm Overview

### Outer Loop (Population Parameters)

The outer loop optimizes the population parameters $\theta$, $\Omega$, and $\sigma$ by minimizing the population objective function value (OFV):

$$\text{OFV} = -2 \log L = \sum_{i=1}^{N} \text{OFV}_i$$

Parameters are internally transformed for unconstrained optimization: - **Theta**: Log-transformed (ensures positivity) - **Omega**: Cholesky factorization (ensures positive-definiteness) - **Sigma**: Log-transformed (ensures positivity)

### Inner Loop (Empirical Bayes Estimates)

For each subject, the inner loop finds the empirical Bayes estimate (EBE) of the random effects $\hat{\eta}_i$ by minimizing the individual negative log-likelihood:

$$-\log p(\eta_i | y_i, \theta, \Omega, \sigma) = \frac{1}{2} \left[ \eta_i^T \Omega^{-1} \eta_i + \log|\Omega| + \sum_j \left( \frac{(y_{ij} - f_{ij})^2}{V_{ij}} + \log V_{ij} \right) \right]$$

The inner loop uses BFGS, falling back to Nelder-Mead simplex if BFGS fails.

#### The search’s curvature

BFGS learns the curvature of the individual objective from its steps, one direction per step. Most of that curvature needs no learning. Writing $g_j = \nabla_\eta f_j$ and $R_j$ for the residual variance,

$$\nabla^2_\eta \ell = \underbrace{\sum_j \left( \frac{g_j g_j^\top}{R_j} + \frac{\nabla R_j \nabla R_j^\top}{2 R_j^2} \right) + \Omega^{-1}}_{M(\eta)} + S(\eta),$$

where $M$, the expectation of the Hessian over the observations, is made of the gradients the search has just computed. So it is formed exactly at every step, and BFGS learns only the remainder $S$ (a structured quasi-Newton method; Dennis, Gay & Welsch 1981). With correlated residuals (`block_sigma`, or a `correlation` line) the two terms are $G^\top R^{-1} G$ and $\tfrac12\operatorname{tr}(R^{-1}\partial_k R\,R^{-1}\partial_l R)$; $f_j$ moves only row and column $j$ of $R$, so the second needs one $n^3$ product per step and not one per random effect. $S$ is scaled down when the total overstates the curvature a step measured. A full step that measures negative curvature doubles the next one.

This changes the path to the mode and not the mode: on the bundled warfarin, IOV, BLOQ, residual-error-IIV and two-compartment examples both searches end at the same objective to $10^{-13}$, in 19-39% fewer steps. From a poor start with one local descent (`inner_restarts = 0`) the two can end in different modes of a subject that has several, in either direction; with the default multi-start they agreed for every subject of 192 out of 193 examples and halved or doubled starts, and on the last one subject of 36 ended in a higher mode at the start values, with the fit’s final OFV unchanged.

Two kinds of search keep the plain metric. Without the exact gradients of the individual predictions there is nothing to form $M$ from (finite differences, or censored rows beside correlated ones). And where the prediction has a kink the objective has no Hessian: an `if`, `min` or `max` that reads a random effect, or a random effect that moves a dose time (a lag, a modeled duration or rate, a zero-order window) or reaches the condition of an `if`, `min` or `max` in `[odes]`, whose kink lies where that time or switch crosses an observation. BFGS copes there because its accumulated metric learns the kink as a steep curvature, which rebuilding it at every step would undo.

#### When an inner solve counts as converged

A subject’s EBE is reported converged only when it is **stationary**: that flag is what `n_ebe_unconverged`, the [`max_unconverged_frac`](../model-file/fit-options.llms.md) trial guard and AGQ’s per-subject acceptance read. BFGS certifies its own result on the gradient norm, $\lVert\nabla_\eta\rVert < \texttt{inner\_tol}$, or — on an objective with a solver noise floor (an ODE, or a transit/IG subject rerouted to its ODE twin) — on the objective-stall stop.

A Nelder-Mead result is certified by the same question, never by Nelder-Mead’s own stopping rule. The simplex stops once its objective values agree within `inner_tol`; on a bowl of curvature $c$ that leaves $\lVert\nabla\rVert \approx 2\sqrt{c\cdot\texttt{inner\_tol}}$, about $10^{-2}$ at the default, so it is a stopping rule and not evidence of a mode. Until \#1527 it was used as one: across the bundled examples, 4,088 of 4,109 Nelder-Mead-recovered EBEs were reported converged while **none** met the gradient test, at gradient norms up to $2.4 \times 10^{7}$. The fallback now accepts its point by the first of:

1.  $\lVert\nabla\rVert < \texttt{inner\_tol}$, with the gradient and metric BFGS used;
2.  on an exact objective, a positive-definite Hessian (central differences of that gradient) and either a **Newton step** $\lVert H^{-1}\nabla\rVert < \texttt{inner\_tol}$ — the EBE lies within `inner_tol` of its mode, the gradient test in $\eta$ units — or a remaining Newton decrease $\tfrac12\nabla^\top H^{-1}\nabla$ no larger than the $10^{-11}(1+|f|)$ the objective-stall stop already treats as flat, so nothing left to gain is resolvable in the objective at all. These are the points BFGS could not finish *because* the objective cannot resolve the last decrease (measured at $10^{-22}$–$10^{-10}$ on most fallback points), which is why they reached the fallback; the second arm is what keeps a tight `inner_tol` (Schnider’s anchor runs at $10^{-8}$) from reporting converged subjects unconverged. The certificate **takes** that Newton step (at most three, and never more than `inner_maxiter`), keeping each one that lowers the objective or, within the objective’s rounding, lowers the gradient norm. Before \#2093 the second arm certified its point in place: at curvature ~100 that admits $\lVert\nabla\rVert \sim 10^{-4}$, and fallback EBEs asked for $10^{-12}$ came back ~$10^{-9}$ from their mode — invisible in the objective, but the FOCEI marginal is not stationary in $\eta$, so the miss enters it to first order;
3.  a gradient polish from the point with the inner BFGS itself, objective-stall stop included, whose exit is the certificate; the polished point is returned only if it is certified. It is no worse than the point it started from beyond the objective’s resolution: every step decreases the objective, except a gradient-verified one ([below](#inner-loop-near-mode)), which may raise it by at most $10^{-11}(1+|f|)$ while the gradient norm at least halves;
4.  on an exact objective that can have one, a **minimum on a kink**: the slope jumps at the point, and nothing lower is found beside it or along the kink ([below](#ebe-on-a-kink)).

A point that passes none — a saddle, a non-convex region, a point far from any mode — is reported **unconverged**. One consequence: a fit whose start values give subjects EBE objectives no solver can certify now has its start guard-rejected instead of scored. `examples/ss_oral_q24.ferx` was such a case under non-interaction FOCE (a population-prediction variance of $\sim 3 \times 10^{-21}$ at its last sample); NONMEM `METHOD=1` terminates at iteration 0 from the same start, and the example now uses FOCEI, which both programs fit to the truth.

The cold multi-start ([`inner_restarts`, `inner_screen`](../model-file/fit-options.llms.md#inner-screen), [`inner_twin_seed`](../model-file/fit-options.llms.md#inner-twin-seed)) keeps the flag of the solve it returns. When a seed’s, screen draw’s or twin seed’s descent replaces the incumbent because it ends lower, the EBE is reported converged only if *that* descent converged. A descent that stopped at `inner_maxiter` is still taken, since it is lower and probably in the better basin, but it counts as unconverged. Until \#2100 it inherited the incumbent’s `true`, so a non-stationary point was reported as a mode and `max_unconverged_frac` did not count it.

#### The first step and the noise floor

Two cases where the objective alone is the wrong guide, both changed in \#2093:

- **A curvature-free first step is bounded to the plausible region.** Every FOCE/FOCEI inner solve starts from the diagonal-Ω preconditioner (#464), whose first step $-\Omega\nabla$ has the gradient’s magnitude. On a steep start that is far too long: an observation on the proportional-variance floor (a zero prediction, e.g. an observation at the lagged arrival) gives $\lVert\nabla\rVert \sim 10^{12}$. The first step is therefore capped, in $\Omega$’s own metric, at the radius of the [runaway region](#runaway-ebes) ($10\sqrt{n_\eta}$ prior SDs), keeping its per-axis shape. A step inside that ball is unchanged. The same bound applies to dense BFGS’s steepest-descent reset and to L-BFGS’s first and fallback directions (#2080, \#2099). On `examples/warfarin_ode_lagtime.ferx` the unbounded step put $\eta_\text{LAG}$ at −800, and the search then walked to $K_A = e^{42}$, where every ODE solve is stiff: three subjects took 1.0–1.7 s each, and now take milliseconds, at the same modes.
- **At an ODE’s noise floor, the exact gradient can still decide.** The objective-stall stop declares convergence once no remaining decrease is resolvable in the objective. When the ODE is integrated tightly enough for the gradient to stay accurate, a full step that keeps the objective within its resolution and at least halves the gradient norm is taken instead, and the search continues. Noise does not halve a gradient repeatedly, so at default tolerances the stop is unchanged. On a route-lag fixture at `ode_reltol = 1e-12` this took re-solved EBEs from $\lVert\nabla\rVert$ up to $1.8 \times 10^{-6}$ to below $10^{-7}$.

#### A start next to the mode

A warm start is often close to the mode of the previous outer evaluation, a few `inner_tol` from the new one. Two rules keep BFGS finishing from there, rather than handing the subject to the Nelder–Mead fallback (#2270). Both apply to exact objectives; the second also to an ODE objective while every gradient its search has taken is exact, none from finite differences, unless the kink escape [below](#inner-loop-kinks) is armed: that escape runs from the stall stop, which verified steps would carry the search past (#3282). Otherwise an ODE objective keeps the rules above.

- **A short step still teaches curvature.** BFGS updates its metric from each accepted step’s pair $(s, y)$ when $s^\top y > 10^{-12}$, *or* when $s^\top y > 10^{-8}\lVert s\rVert\lVert y\rVert$. Near the mode $s^\top y \approx \lambda\lVert s\rVert^2$ is tiny for every step, so the absolute test alone stopped updating the metric, and the search zigzagged to `inner_maxiter`. On `examples/warfarin` the inner objective evaluations fell from 143,927 to 18,424 with both rules, and the BFGS failures from 63 to 2. With every IOV warm start at the previous mode (η̂, κ̂), as \#2271 makes it, `nested_levels_3` had 24 such failures and went from 100,960 to 16,879 evaluations. An ODE objective keeps the absolute test only: there a short step’s $y$ is the solver’s noise, which the relative test would admit as curvature.
- **The gradient verifies a step the objective cannot resolve.** When a step’s predicted gain is below $10^{-11}(1+|f|)$, the same verification as at an ODE’s noise floor runs first: the full step is taken when it keeps the objective within that resolution and at least halves the gradient norm. Otherwise the line search runs as before. This only accepts steps. On an exact objective the solve still counts as converged only at $\lVert\nabla_\eta\rVert < \texttt{inner\_tol}$; on an ODE objective the stall stop above still applies once the steps stop verifying. On an ODE objective with the exact gradient, the line search used to backtrack such a step to a near-zero length, which the objective could not tell from no move, and the stall stop fired. A warm re-solve after the mode moved by $7 \times 10^{-7}$ (a transit + IOV model on its ODE twin, `ode_reltol = 1e-10`) stopped $1.4 \times 10^{-8}$ short of the mode in η, a first-order error in the FOCEI objective. With the verified steps it converges to $\lVert\nabla_\eta\rVert < 10^{-12}$, $2 \times 10^{-14}$ from the mode. On the bundled nonlinear ODE examples the final OFV moved by at most $8 \times 10^{-11}$, at the same run time. A finite-difference gradient carries the solver’s noise, so a search that has taken one — under `gradient = fd`, or at a point the exact gradient declines — keeps the line search.

#### A kink in the individual objective

A prediction clipped at a threshold (`y = if (x - TH < 0) 0 else x - TH`) puts a kink in a subject’s individual objective wherever a record crosses it, and the inner search can go wrong there in two ways (#3159).

- **A stall on a kink’s valley floor.** BFGS arrives on the kink, where the gradient is large and points across the valley, and every step along the valley gains less than the objective-stall stop treats as flat. The stop certifies that point at $\lVert\nabla\rVert \approx 10$, up to 0.175 above the minimum of the individual objective, with nothing flagged. A large gradient is not what is wrong: the *minimum* of such an objective is itself a kink minimum, also certified at a large gradient. So, when the stall stop of an ODE model’s search fires at $\lVert\nabla\rVert \ge 1$ (the noise floor of a smooth ODE objective is at most about $6 \times 10^{-3}$), the gradients at the point and at $\pm 10^{-5}$ along each axis are taken, and their convex hull is asked whether it contains zero (gradient sampling, Burke–Lewis–Overton). If it does, the point is a minimum and is certified as before. If not, the hull’s minimum-norm element is a descent direction along the valley; the search steps along it and restarts. It runs by default only on a model with a kink on its prediction path: an `if`, `min`, `max`, `clamp`, `abs`, `floor`, `ceil` or `round` that reads a random effect or a state, in `[individual_parameters]` or a `y` readout (#3210). `inner_kick = true` runs it on every model. A smooth ODE objective can stall there too: in a one-η flip-flop transit fit the escape moved 55 of 390 solves by up to 0.75, back and forth between outer evaluations, so BOBYQA could not settle. An `[odes]` switch or an η on a dose time is a kink it does not detect; a closed-form model has no stall stop.
- **A second mode a barrier away.** A record that crosses the threshold between two points makes a second local minimum close to the first (0.011 away in the fixture) that no descent from the incumbent reaches. A kicked solve kicks each informative coordinate (at most 16, widest prior first) by $\pm 0.25$ prior standard deviations and keeps a descent of at most 12 iterations from each when it ends lower by more than $10^{-9}$; a subject with one mode ends where it started. The search’s solves kick too: kicked in the final pass only, a fit’s final EBE check (#833) reported the search’s unkicked EBE, which scores lower on OFV (the log-determinant jumps at the kink). `inner_kick` says where (#3219): `auto`, the default, where the escape runs by default, except in the `W_ODE_OFV_NOT_SETTLED` re-score (it tests tolerance, not modes), so no other model changes; `true` in every solve that reads it, any model, 2-20× on fast ODE examples without a kink; `false` never (the escape still runs). AGQ’s FD salvage, IMP, IMPMAP and `suggest_start` do not read it yet (#3395); a FOCE mixture’s class solves do.

On the fixture of \#3159 (40 subjects, one subject objective each), 4 subjects ended 0.175, 0.165, 0.055 and 0.032 above the minimum; with both, none does. Fitted (6 subjects, `tests/fixtures/clipped_decay`, Linux), the default reaches OFV −4844.3147 converged under bfgs and lbfgs; `inner_kick = false` ends unconverged, bfgs there with `W_EBE_START_DEPENDENT`, lbfgs 2.66 above. The reported EBE being the lower mode moves a flagged model’s OFV against `false`: at `maxiter = 0`, FOCE −4826.219 → −4825.744, Laplace +0.477. The OFV of a fit with an EBE on a kink depends on which side it lands: the FOCE log-determinant jumps there, so the individual objective, not the OFV, is what is minimised. Two multi-start starts whose `ETA_TH` variance collapsed still end unconverged (measured before \#3219).

##### A cold re-solve on the other side of the kink

The verified stop of an NLopt fit re-solves the EBEs cold and treats a materially worse cold OFV as start dependence, which sends the stop to a restart ([verified stops](../estimation/optimizers.llms.md#gradient-stop-verification)). At a kink the cold search can stop a hair from the held EBE on the other side of it: the FOCE term jumps while the mode does not move (#3578). So a subject whose cold term differs from its held one by more than $10^{-3}$, either way, keeps its held EBE when all of these hold: the warm verification legs ended on an NLopt tolerance stop (`FTOL_REACHED`, `XTOL_REACHED` or `SUCCESS`, not a budget), the two EBEs score within $10^{-3}$ of each other in the individual objective (as $-2\log L$, either way), and that objective has no barrier on the segment between them (7 interior samples, none more than $10^{-3}$ above the higher end). Neither side’s term is the FOCE term at the mode, which the linearisation does not define on a kink, so where the cold solve judges the held EBEs (here, and in the final checks below) the held one is kept in both directions (#3588): it is the term the estimates minimise, and a cold search’s last digits move neither the OFV nor the verdict. A lower cold term on the held mode is no lower mode and does not count toward a [basin shift](#cold-solve-better). A second mode, a barrier away, still reads worse; so does a cold descent that stopped short of the mode, and a held EBE the cold one beats in the individual objective, since neither is at its mode. A subject given its held EBE back is not named in the cold solve’s `W_EBE_NOT_STATIONARY` warning, which described the cold search; it stays named in the screen warning (#2013), since the held EBE is at the mode the screen found and the descent from η = 0 still stops short of it (#3588). The `W_EBE_START_DEPENDENT` messages that print the cold objective say how many subjects it gave back. The rule does not run under Laplace/AGQ, under non-interaction FOCE with a prediction-dependent error model (whose search holds the variance at $R^0$), or with `block_sigma` correlations estimated away from their declared values: there its two objectives are not the fit’s. On `tests/fixtures/clipped_decay` with `inner_kick = true` (macOS arm64), the cold re-solve of one subject stopped $1.2 \times 10^{-3}$ from its held EBE, 8.20 worse in its term and $1.6 \times 10^{-4}$ in the individual objective. That cost two restarts and a start probe that ended at the same OFV, −4844.314733, in 342 outer iterations.

The collapse and rail completions re-score the stop the same cold way before they probe it ([variance collapse](../estimation/optimizers.llms.md#variance-collapsed-below-start)), so the re-score gets the same test of one mode, at the stop’s own θ and not for a mixture: a subject it found on the stop’s EBE but scored worse keeps the stop’s EBE, and the re-score drops by exactly the difference between that subject’s two terms. Only that direction: the re-score is the baseline the probes, cold too, are read against, and a probe that lands on a kink’s lower side must not read as downhill of a re-score lifted to the higher one. The warm-leg condition has no counterpart there, since the stop has already been reported. On the same fit the re-score read −4836.111153 against a probe at −4844.314030, and the completion resumed a run that ended at the stop’s OFV. With both, the fit converges in 95 outer iterations at the same OFV, against 74 without kicks. On Linux, the reference platform, the cold re-solve of that fit does not cross the kink, and the four `clipped_decay` cases take the same iterations to the same OFV with and without the rule.

The final EBE check of Gauss–Newton and the trust region, which compares a cold re-solve with the optimizer’s own EBEs at the final estimates ([Gauss–Newton convergence](../estimation/gauss-newton.llms.md#convergence); the trust region runs the same check, \#2097), applies the same test against those EBEs, with no tolerance-stop condition, since they are the final estimates’ own (#3588): a same-mode subject is not named in `W_EBE_START_DEPENDENT` and, under the trust region, is not reported at its cold term, higher or lower; a lower one no longer demotes the fit as a basin shift. On Linux this changes no `clipped_decay` result; a start probe’s Gauss–Newton restart there had read one subject’s 6.49 kink gap as start dependence, in a warning the probe does not report. With such a subject given back, a real lower cold mode in another subject is no longer masked by it, and is reported as a basin shift (#1565).

##### An EBE on a kink

With an estimated infusion duration or rate, an EBE often lies exactly where the infusion ends at a sample time (#3774). The slope of the individual objective jumps there, so tests 1 to 3 of the [convergence check](#inner-loop-convergence) often cannot pass, and the fourth test decides. It runs only on an objective that can have a kink: a random effect moves a dose time of the subject (a lag, an infusion’s duration or rate, the bioavailability of a given rate), the model is flagged by the list above (`if`, `min`, `max`, `clamp`, `abs`, `floor`, `ceil`, `round`), or `inner_kick = true`. A mode that the multi-start adopts gets the same check. Before, such subjects counted as unconverged; with enough of them the starting point was rejected, and the fit could end far above it.

The individual objective is minimised there, but the marginal is not smooth: its Hessian is taken on one side of the kink, so the subject’s term can jump (up to 0.16 was measured) when the EBE crosses it, and the outer gradient and the standard errors treat the EBE as a smooth mode. No warning names these subjects. Such fits can have several local minima; compare fits from different starting values.

##### Stalls the escape does not check

The stall escape does not run on every stall: not without an analytic inner gradient (under `gradient = fd`, or on a model outside its scope), where its gradient samples would carry the solver noise the stall stop tolerates, not on a model with no detected kink unless `inner_kick = true`, not on the multi-start’s screen and twin-seed descents, and not once 25 escapes are spent. A subject the stop certifies at a raw $\lVert\nabla\rVert \ge 1$ in one of those cases, or whose escape samples were not finite, or where the escape skipped the check because the step into the stall started at a small gradient, is named in `W_EBE_NOT_STATIONARY` (#3205). An escape that finds no lower point certifies as before. The EBEs may then sit above their minima: with `gradient = fd` on the fixture of \#3159, subject 17 ends 4.6e-3 from its minimum, against 4.2e-6 under the analytic gradient. At an estimating fit’s end the warning follows the reported EBEs: a subject is named for a stall in the cold re-solve while its reported EBE is at that solve’s mode, unless a final check gave it back the optimizer’s EBE at that mode ([kink cold side](#inner-loop-kink-cold-side), \#3578, \#3588), and for one in the re-solve seeded at the optimizer’s EBEs where that re-solve’s EBE replaced the cold one; a stall in the optimizer’s own EBEs is not tracked (#3560). Where the model supports an analytic inner gradient, refit without `gradient = fd` and with `inner_kick = true`; once the 25 escapes are spent, more cannot help. On a smooth model under `gradient = fd` the stall can be the gradient’s noise rather than a kink: `mm_oral` under `gradient = fd` names 4 subjects.

#### A likelihood that jumps

FOCE, FOCEI, Laplace at any `n_agq`, Gauss-Newton and VI assume that a subject’s likelihood is a smooth function of its random effects. It is not where a random effect moves

- the lag time of a **bolus** into the observed compartment: the prediction jumps when the arrival passes a sample;
- a **condition** or a rounding (`if`, `floor`, `ceil`, `round`) that reads the effect;
- the lag time of an **absorbed or infused** dose, the modeled **duration or rate** (`D{n}`, `R{n}`) of an infusion, or in `[odes]` the `lag=` of `first_order(...)` and `zero_order(...)` and the `dur=` of `zero_order(...)`: the prediction keeps its value there, but its slope jumps.

`W_LIKELIHOOD_NOT_SMOOTH` names the effect and the lag time, duration or rate, or says that it is a condition. In a chain it speaks of the last stage that estimates; of a trailing `agq_eval_only` stage it says that its OFV is in doubt. Distance of FOCEI from the best fit known, in exact −2 log L, on simulated data, one start per fit at or near the true values:

| Lag time with a random effect | Data sets | FOCEI above the best fit |
|----|----|----|
| bolus, one compartment, 32 or 40 subjects | 10 | 2 to 462 |
| first-order absorption, `KA` 8 or 25 per hour, 60 subjects | 8 | 2 to 33 |

Use `method = saem` and score the fit with [`imp`](../estimation/importance-sampling.llms.md), for example `method = [saem, imp]` with `imp_eval_only = true`. The standard errors that SAEM, IMP and IMPMAP report come from a FOCEI or Laplace objective, so on a likelihood that jumps they can be far off as well.

**Not covered**, so silent although the likelihood may not be smooth: a condition that ferx cannot follow to its random effects, such as one that compares a model state; a model with a block that ferx cannot read for this purpose, for example one that uses `mod`; a random effect on the bioavailability of an infusion with a given rate, which moves its end; and a `lag=` on a `weibull(...)` input.

**A false alarm** is possible: a condition that no value of the effect can change. `if (X > 0)` is recognised when `X` is log-normal, other such guards are not; and of a name that is assigned twice, both assignments count.

#### Where the residual variance is taken

Under **FOCEI** (and Laplace/AGQ) $V_{ij} = V(f_{ij}(\eta_i))$, the variance at the individual’s own prediction. Wherever the EBEs feed the [Sheiner–Beal marginal](#standard-foce) — **non-interaction FOCE** (`method = foce`, or Gauss–Newton with `interaction = false`), and the OFV, covariance step and SIR weights of any fit run with `interaction = false` — the variance is held at the population prediction for the whole search: $V_{ij} = R^0_{ij} = V(f_{ij}(\eta{=}0))$, the same $R^0$ that marginal uses, so it is linearised around the mode of the objective it was built for. This is NONMEM `METHOD=1` without `INTER`. With IOV the population prediction has every κ at zero too. Additive error is unaffected ($V$ does not depend on $f$); for proportional and combined error the EBEs, and with them the FOCE OFV, estimates and CWRES, depend on the choice. Until \#1722 ferx used $V(f(\hat\eta))$ in the FOCE search as well: on `warfarin_iov` at NONMEM’s own estimates (σ ≈ 20%) that put the OFV 0.74 below NONMEM without IOV and 1.28 below it with IOV. Both now agree to 1e-6 (`tests/foce_ebe_variance_nonmem_anchor.rs`).

The analytic covariance Hessian carries this frozen-variance mode exactly: it is the second derivative of the profile objective along the mode’s tangent (`Uᵀ∇²Ψ U`, see [the analytic gradient](../estimation/optimizers.llms.md#analytic-foce-focei-gradient-analytical-pk-models)), so the `R⁰(f(η = 0; θ))` channel through which θ moves the mode is just another term of it. FOCE fits with proportional or combined error get the analytic R-matrix like every other.

One consequence: a row whose population prediction is near zero under a proportional error ($f(\eta{=}0) \approx 0$, e.g. before absorption) enters the FOCE EBE search with weight $1/R^0 = 1/(\sigma f)^2$ — or $10^{12}$ at $f = 0$ exactly, where the zero variance is replaced by `1e-12` — so the search fits that row almost exactly. Add an additive component to the error model when the typical prediction can be zero at an observation.

## Gradient route (analytic vs FD)

The BFGS gradient is the **exact analytic η-gradient** when the model is in scope, and central **finite differences (FD)** otherwise. It is computed by recording the production predictor itself — closed form, event walks, user ODEs or a compartment-free readout — over forward η-duals, with no tape (the same recorder the [adjoint outer gradient](../estimation/optimizers.llms.md#analytic-foce-focei-gradient-analytical-pk-models) tapes).

The route is resolved **per subject**, so individual subjects fall back to FD for features outside that scope.

The analytic route is the default (`gradient_method = auto`); one recording replaces FD’s `~2·n_eta+1` predictions per inner step, so it is exact and faster as the parameter count grows. Use `gradient_method = fd` only when you want to force finite differences.

What follows is the detail behind that one-line answer:

- [Reading the resolved route](#reading-the-resolved-route) — what the startup banner tells you.
- [The outer-loop route is reported as a warning](#outer-loop-fd-fallback) — why `gradient_method_outer` is model-level.
- Analytic scope — [models and readouts](#analytic-scope-models-and-readouts), [likelihood and scaling](#analytic-scope-likelihood-and-scaling), [dose events](#analytic-scope-dose-events), [absorption and steady state](#analytic-scope-absorption-and-steady-state).
- [Known FD fallbacks](#known-fd-fallbacks) — what is still finite-differenced, and why.
- [Moving boundaries and one-sided derivatives](#moving-boundaries) — where analytic and FD legitimately disagree.
- [Model-size and readout scope limits](#model-size-scope-limits), [non-finite individual objectives](#non-finite-individual-objectives), [runaway EBEs](#runaway-ebes).

### Reading the resolved route

The startup banner reports the route **actually resolved** across the population — not just the requested setting — so a silent analytic→FD fallback is visible:

      gradient: analytic  [requested: auto]

When the population splits across routes, the banner shows per-route subject counts, e.g. `analytic ×118, FD ×3`.

This `gradient:` line appears for gradient-driven estimators (FOCE/FOCEI/GN) and for `imp`, which reuses the EBE Hessian built via the same route. SAEM is sampling-based and reports its E-step kernel on a `sampler:` line instead — see [SAEM](../estimation/saem.llms.md).

### The outer-loop route is reported as a warning

The `gradient:` banner and the `gradient_method_inner` field describe the **inner** (per-subject EBE) loop. The **outer** (population parameter) loop has its own scope, and its reported method — `gradient_method_outer` in the fit output — is deliberately a **model-level** statement: it answers “may this model use the exact analytic outer gradient”, not “did every subject get one”.

The two can disagree. A subject no recorder serves — an out-of-scope ODE dose event, or any subject whose inner Hessian is not positive-definite at the trial point — is salvaged individually, while the model as a whole stays in scope and keeps reporting `analytic`. Since \#1154 that mismatch is stated rather than left to be inferred from the run time:

    1 of 32 subjects could not be given the exact analytic outer gradient at the EBE the
    optimizer held during this fit (e.g. subject 7) (1 with a shape no analytic recorder
    serves, or a recording that failed or came back non-finite at some trial point) and used
    reconverged finite-difference outer gradients because no analytic recorder serves them:
    recording their exact derivatives failed, as it will at every parameter point. Those
    gradients include the EBE-response term but are slower. The reported outer gradient
    method is the model-level route, not the per-subject one.

A fit in which every declined subject was served exactly at its re-solved EBE (below) has no fallback to report and emits no warning. The consequence sentence is chosen per subject from what actually ran: reconverged finite differences (structural, or the exact route failed too), the exact gradient at the re-solved EBE (named only beside another group), or zero (the subject was repelled, or the blown-up-trial guard dropped it).

The parenthesis counts the declined subjects by cause (#2713), one clause per cause:

- **an inner Hessian at the EBE that was singular, or indefinite at an EBE that was not stationary**: the exact gradient needs a nonsingular `H` at a stationary `η̂`, and this subject’s EBE was off a strict mode at some trial point. A large count here points at hard-to-locate or multimodal EBEs rather than at the recorders.
- **a shape no analytic recorder serves, or a recording that failed or came back non-finite**: no recorder served the subject at that point, either because its records are outside the recorders’ scope or because a prediction, Ω factor or gradient component was not finite there.

The counts cover every trial point of the fit, including rejected ones. A subject that declined for both causes is counted under each, so the counts can add up to more than the declined total.

#### What a declined subject is charged

A subject the analytic gradient declines at a trial point is never given a held-EBE gradient, which omits the EBE-response term $\tfrac12\,\partial_\eta\log|\tilde H|\cdot\mathrm d\hat\eta/\mathrm dx$ and so biases every step it enters (#1529, \#3004). It takes one of two gradients, both of which carry that term:

- **Exact, at a re-solved EBE.** The subject’s EBE is re-solved at the trial point (warm from the held one, at the finite-difference stencil’s tight tolerance) and the adjoint is run there: one inner solve and one adjoint pass. This serves a decline that is a property of the point, such as an inner Hessian that is not positive definite at an EBE off its mode. Under IOV the re-solve is the joint $(\hat\eta, \hat\kappa)$ mode. Beside subjects that did fall back, the warning says so: `were re-solved to their EBEs at the trial point and given the exact analytic gradient there`. The re-solved mode is handed back to the EBE store as a polished mode is, so the next evaluation starts there and the subject does not decline again from the same off-mode $\hat\eta$.
- **Reconverged finite differences.** Where the adjoint declines the subject at the re-solved EBE too, and for a **structural** decline (one the subject takes at every parameter point because its exact recording fails, \#1536), the gradient is the central difference of the subject’s objective with its EBE re-solved at every probe (`2·n_free` warm solves). A structural subject skips the exact attempt, since it would fail again. On a 31-subject fluconazole model with paired total/unbound rows, L-BFGS stalled at OFV 807.9 on the held-EBE gradient against 738.0 with the reconverged one (NONMEM: 734.6). The warning names the two cases separately.

A declined subject that is **repelled** at the trial point (its objective is the `1e20` sentinel) contributes a zero gradient: the population objective there carries the sentinel, so no line search accepts the point and its gradient is never used to take a step. The warning names it as `contributed no gradient at the trial points where they declined`. The blown-up-trial guard (#1520) applies before either gradient, [below](#blown-up-trial-salvage).

Because the gradient at the reported estimates is then exact for every subject served at a re-solved EBE, `final_gradient_source` reads `analytic` there; it reads `finite_difference` only when a subject took the finite-difference route.

#### How declines are counted

The count is **recorded as the fit runs**, from the gradient evaluations that actually happened — not predicted by probing the provider at some chosen parameter point. That distinction is load-bearing, because a decline is not purely a property of the subject’s records: the separability check on modeled infusion windows reads the *resolved* durations and lag times, so a subject can decline at `η = 0` and be served at its EBE. A probe would announce a fallback that never occurred.

Recording also means the warning is self-gating. A derivative-free BOBYQA fit (including a `[mixture]` model on `optimizer = auto` without an analytic outer gradient, which resolves to BOBYQA as a single population does), a Gauss-Newton or trust-region fit, a `reconverge_gradient_interval = 1` fit that forces the reconverged gradient on every evaluation, and an `outer_maxiter = 0` evaluation-only run never select the analytic branch for the optimizer, so they have nothing to record and say nothing. The one outer gradient most of them do evaluate — the flat-θ pre-flight check at the start estimates — keeps its own record, which is discarded. Conversely, any recorded decline is by construction a mismatch with the model-level label — including when *every* subject declines, which is the case that label gets most wrong.

#### Declines at a non-positive-definite inner Hessian

The provider is not the only thing that can decline. The outer *assembly* inverts each subject’s exact inner Hessian $H = \partial^2 l_i/\partial\eta^2$ to form $\mathrm{d}\hat\eta/\mathrm{d}\zeta = -H^{-1}M$, and it does so with a Cholesky — so a subject whose $H$ is not positive definite declines there too, and takes the same salvage as a provider decline. This is common away from the mode: $H$ carries the residual $\times$ prediction-curvature term that the Gauss-Newton $\tilde H$ drops, and 4 of the 10 subjects on the bundled `examples/warfarin.ferx` fail that Cholesky at $\eta = 0$ while all 10 are positive definite at their EBEs.

That gate looks one degree too strict, because $-H^{-1}M$ needs $H$ only **nonsingular**. It is not, and the distinction is worth stating because it is easy to get backwards. At an unconstrained local minimum a nonsingular Hessian *must* be positive definite. So a failed Cholesky on a nonsingular $H$ is a proof that the $\hat\eta$ handed to the assembly is **not the minimizing EBE** — and $-H^{-1}M$ is the derivative of the inner stationarity condition $\partial l/\partial\eta|_{\hat\eta} = 0$, which therefore does not hold either. Inverting anyway would follow a saddle or non-stationary branch rather than the profiled minimum the outer objective is defined by. The Cholesky is not a conservative matrix-shape check; it is the precondition detector, and it is the only one on this path.

This was measured rather than assumed ([\#1513](https://github.com/FeRx-NLME/ferx-core/issues/1513)). Substituting a full-pivot LU makes a 100-subject transit-absorption fit 12% faster and eliminates all 16 of its declines, but over those 16 events the resulting gradient disagrees with the reconverged finite-difference one by a median relative $0.378$ — against a $1.4 \times 10^{-3}$ noise floor measured on the *same fit’s* positive-definite subjects — and points in a near-orthogonal direction (cosine $0.032$) at the worst of them. The $H$ matrices are well conditioned throughout, so that is the broken precondition, not a numerical artifact. The fit still lands at the same optimum, which is exactly why an OFV comparison cannot settle a question like this one.

The practical reading for a user: a `gradient:` banner of `analytic` together with a per-subject fallback warning means some subjects’ inner loops are finishing away from their optimum, not that ferx is being needlessly cautious. Those subjects get the exact gradient at a re-solved EBE (reconverged finite differences if that fails too) at those points.

#### Why an inner loop finishes away from its optimum

“Finishing away from the optimum” has a specific, fixable cause on closed-form absorption models, found by instrumenting every one of the 19,924 inner solves in the fit above ([\#1519](https://github.com/FeRx-NLME/ferx-core/issues/1519)).

An inverse-Gaussian closed form is valid only while absorption outruns elimination ($k_e < 1/(2\,\mathrm{MAT}\,\mathrm{CV}^2)$); so was a transit one ($k_e < K_{tr}$) until [\#3258](https://github.com/FeRx-NLME/ferx-core/issues/3258), which serves every rate in closed form, and the measurements below are of that earlier transit reroute. Outside that domain — the flip-flop regime — ferx reroutes the subject to the model’s ODE twin, which is valid in both regimes. The reroute is a function of $(\theta, \eta)$, not of the subject’s records: a fit can start in-domain and closed-form, and walk across the abscissa as $\theta$ moves. From that point on, that subject’s individual objective is an adaptive RK45 integration, and so carries the solver’s local-error noise floor.

The inner loop already has the right response to a noisy objective — the objective-stall stop, which accepts a point whose objective has flattened and whose gradient has stopped improving, instead of chasing a `gnorm < inner_tol` target that solver noise makes unreachable. Until \#1519 that stop was keyed on the *subject-static* reroutes only (a time-varying covariate, a `TIME` reference, IOV), so it stayed off for every flip-flop-rerouted subject. The measured consequence, on `examples/one_cpt_transit.ferx` + `data/datsim_oral.csv`:

| inner solves | exit on `gnorm < tol` | analytic vs. FD $\partial l/\partial\eta$ |
|----|----|----|
| closed form, in domain (1,529) | 1,529 (100%) | $6.9 \times 10^{-9}$ |
| flip-flop, on the ODE twin (18,395) | 9,626 (52%) | $1.2\!-\!4.0 \times 10^{-4}$ |

Every one of the fit’s 8,769 non-converged inner exits — 4,957 that exhausted `inner_maxiter`, 3,812 whose line search found no representable decrease — was a flip-flop-rerouted solve, and none of the in-domain closed-form solves failed. Each failure then bought a Nelder-Mead recovery of up to $5 \times$ `inner_maxiter` iterations, which is where the wall clock went: **142.6 s before, 3.5 s after**, OFV 1215.9771 → 1215.9777. The recovery is not free in accuracy either — on the worst single-subject case measured, it returned an $\hat\eta$ whose gradient norm was $2.4 \times 10^{-1}$ where the stalled BFGS point read $1.1 \times 10^{-4}$.

What this does **not** do is make the declines go away: 16 decline events before, 15 after. A subject whose objective is an RK45 solve at default tolerances cannot resolve its gradient below roughly $3 \times 10^{-4}$, so its exact $H$ can still be indefinite at the point it stops. The gradient those subjects *are* served agrees with the reconverged finite-difference reference at the same $1.2 \times 10^{-3}$ median relative error as the fit’s own positive-definite subjects, measured the way \#1513’s table was — so the change buys time, not accuracy, and does not spend accuracy to get it.

#### The salvage is not bought at a blown-up trial point

A reconverged salvage — every declined subject before \#1529 — costs `2·n_free` warm EBE re-solves for one subject, and much of that spend used to land on trial points the optimizer was about to reject anyway — line-search steps whose objective sits thousands to $10^{15}$ units above the incumbent ([\#1520](https://github.com/FeRx-NLME/ferx-core/issues/1520)). Since \#1520 a declined subject at such a point contributes nothing to the outer gradient there instead of buying the salvage, and the warning above says how many salvages were skipped.

Two gates, both required, both in the same units — excess of a `−2LL` over its value at the reference point, per observation:

- the **population** is worse than the reference by more than 12 per observation, and
- the **subject’s** own contribution is worse than its reference value by more than 12 per observation of its own.

The line is measured, not chosen. Every salvage of every gradient-based fit of the bundled examples was instrumented (118 decline events at points worse than the incumbent, default L-BFGS and SLSQP, 13 example–optimizer pairs): at ordinary rejected trials the subject excess tops out at 6.0 and the population excess at 4.5 per observation; at blown-up ones they start at 21.8 and 36.4 and run to $10^{19}$. Twelve sits in that gap, the widest in either distribution. It is an excess and not a ratio because a `−2LL` difference is unit-free and a `−2LL` is not — the incumbent objective is negative on 9 of the 13 pairs — and per observation because a rich subject legitimately moves by tens of units between ordinary trials.

The gates are only a *rejected-trial guarantee* when the reference is the point the optimizer’s own acceptance test compares against, and that point is not in general the best evaluation seen: a rejected trial can undercut the current iterate without passing sufficient decrease, and SLSQP’s inexact line search accepts its eleventh trial without sufficient decrease at all (`slsqp.c`, `L200`: `line > 10`), then requests the gradient there as the new iterate. Measured against the best evaluation, a guard could drop a subject’s term at such an accepted point and feed the hole into the optimizer’s Hessian update (PR \#1525 review). So the reference is chosen per optimizer, from its acceptance test, or the guard is off:

| outer optimizer | gradient at a rejected trial point | guard |
|----|----|----|
| NLopt SLSQP | requested only at the first trial of a line search (`mode = −2`) and discarded when that trial fails the L1-merit test; later trials request no gradient; the accepted iterate is re-evaluated with its gradient (`mode = −1`) at the same point | **on** — fires only at a *fresh* point (one whose `x` differs from the previous evaluation’s, i.e. a first trial) and measures against the last point at which a gradient was requested, which is then the current iterate; a first trial worse than the iterate fails the merit test and is rejected. The `line > 10` acceptance is a re-evaluation at a non-fresh point, where the guard is off by construction |
| NLopt MMA | requested at every inner candidate, copied into the model only when `fcur < minf` | **on** — measures against the best evaluation, which with bounds only is exactly MMA’s acceptance reference |
| NLopt L-BFGS (Luksan) | requested at every trial and *read*: `pnint1` interpolates the next step length from the rejected trial’s directional derivative; acceptance is relative to the current iterate, which ferx cannot observe, and a trial that passes sufficient decrease but fails the curvature condition is rejected yet can be the best evaluation seen | **off** — no reference ferx can form is a rejected-trial guarantee for a trial near the iterate. One above the start of the run is certain to be rejected, and there the salvage is bought [for its slope only](#slope-salvage) |
| built-in BFGS / L-BFGS | never requested: the backtracking line search evaluates the objective alone; the gradient runs only at the accepted point, measured against the previous accepted iterate | unreachable at a rejected trial by construction |
| Gauss-Newton, trust region, BOBYQA | never reach the per-subject assembly, or never form a gradient | not applicable |

Measured on the bundled examples: under SLSQP, every fit on which the guard fires (10 examples, 1 to 13 skipped salvages each) keeps every estimate, standard error, OFV, iteration count and sdtab byte-identical to the unguarded run, at up to 4× less wall time where the salvage dominated (`mm_multistart`, 18.2 s → 4.5 s). Under NLopt L-BFGS, the default for analytic models, the guard changes nothing. The bundled reproducer `examples/one_cpt_transit.ferx` + `data/datsim_oral.csv` is unchanged to the byte under either optimizer: after \#1519 its 15 remaining declines all sit at one trial whose excess over the incumbent is 33 units on 1,200 observations — nothing there is blown up.

#### Under L-BFGS a hopeless trial costs two solves

NLopt’s L-BFGS accepts a trial only when it is lower than the current iterate, so its iterates descend from the point the run started at. A trial **above that start** is therefore rejected, wherever the iterate is by then. The line search reads one number from its gradient, the slope along the step, and the update of the Hessian approximation reads nothing. For a subject that would need reconverged finite differences there, ferx takes that slope with **two** re-solves along the step instead of `2·n_free`. The two give the same slope up to the error of the differences, so such a fit can take another path after the trial, and end elsewhere on an objective with several optima.

The slope applies to FOCE and FOCEI, with and without IOV. Laplace and quadrature form their scores together with the objective, before it is known that the trial is rejected, and a mixture has its own salvage: they still pay in full.

#### Under L-BFGS a trial without an objective costs no gradient

At a trial where a subject has **no objective at all** (an ODE solve [did not finish](../model-file/ode-models.llms.md#unfinished-solves), or the prediction is not finite) the optimizer bisects and reads no gradient, so none is formed. An inner search that starts at such a point ends there, instead of taking finite differences between failed solves.

### Analytic scope: models and readouts

The analytic route serves the analytical 1-/2-/3-cpt PK models and — since \#410 — in-scope user-`[odes]` models (via the compiled per-subject plans over the ODE solver), including multi-endpoint **per-CMT** Form-C readouts (`y[CMT=N] = …`, since \#439) and Form-C readouts that reference a θ/η **directly** (e.g. `y = central/V1 * (1 + ETA_CL) + TVBASE`, since \#486 — each bare θ/η in the readout is desugared into a hidden individual parameter so its `∂y/∂θ`/`∂y/∂η` rides the same individual-parameter sensitivity chain; a readout referencing a neural-network output or a generated network weight is served too, the weights being θ leaves of the plan).

An `[odes]` RHS with a `max`, `min` or `if` on a state (e.g. `CE = max(eff, 0)`) is analytic too, on both loops: the compiled plan records both arms and the condition as data, so its gradient is exact for the arm that holds at each evaluation (#3350; before, every such subject’s plan failed and the fit ran on finite differences with `W_PLAN_FD_FALLBACK`).

A structural parameter that reads the **event-time built-in** `TIME`/`time` (a NONMEM `$PK IF (TIME.GE.45) CL=…` time-dependent switch) is analytic since \#486 too: the per-event time is threaded into the same event-driven walk (recorded into the compiled plan) used for time-varying covariates, so its `∂f/∂θ`/`∂f/∂η` are exact rather than finite-differenced — covering **closed-form** (non-IOV and IOV — each occasion’s stacked `[η_bsv, κ]` seeding is evaluated at the event time) and **ODE** (non-IOV and IOV) models alike. `TIME` composes with the other event-driven-walk features too: a direct `pk(...=TIME)` mapping (desugared into a synthetic individual parameter, \#486), a built-in absorption **input-rate forcing** (the walk carries `R_in` alongside the per-event time, \#486), and a non-zero ODE **`init(...)` baseline** (the walk seeds the init state, \#486) — none of these remains a `TIME`-specific fallback.

Separately, an `[odes]` RHS that reads the **`TAD` built-in while the model carries an estimated lagtime** is analytic on both loops and under IOV since \#1070. `TAD`’s anchor is the dose’s *lagged arrival*, so it moves with the lagtime: it is threaded through the sensitivity walks as a dual carrying `∂TAD/∂ALAG = −1`, rather than lifted into the RHS as a constant. While it was lifted, that term was missing from the analytic chain everywhere the trajectory is integrated — not merely at a dose event. Predictions were unaffected — only the gradient (the closed-form route had a *value* defect for the same built-in, fixed separately in [\#1124](https://github.com/FeRx-NLME/ferx-core/issues/1124); such models now always integrate) — but FOCEI builds its `h` matrix from that gradient, so the error reached the reported OFV: 66%–68% on the lag axis against finite differences of the production predictor, and 0.176 OFV against NONMEM where the fixed route now agrees to 0.0004 (`nonmem_anchor/tad_lag_*`). The anchor also carries its jet **before the first dose arrives**, where both ODE predictors anchor the pre-arrival window at the subject’s first arrival (#1073) and an `init(...)` baseline gives that window live state. Neighbouring cells are unchanged because they never carried the term: `TAFD` anchors at the *unlagged* first dose time, a per-route absorption lag does not move the `TAD` anchor at all, and a literal constant lagtime carries no derivative — all three were exact before and remain so.

`TAD` combined with a **steady-state** dose is analytic too when the SS dose carries no lagtime: the dual run-in replays production’s per-window clocks (`TAD` from each cycle’s pulse, an infusion’s quiet window continuing at `T_inf`), so its cycle recurrence is the value path’s. A lagged SS dose and an RHS reading `TIME`/`T`/`TAFD` under SS are analytic as well: the dual run-in replays production’s per-window clocks.

### Analytic scope: likelihood and scaling

#### LTBS

**Log-transform-both-sides (LTBS)** on *analytical* models is now analytic on **both** loops for the plain closed-form path — the inner EBE gradient applies the same `g = ln(f)` jet as the outer since \#665, with the covariance step reconverging the EBEs tighter (`cov_inner_tol`, default `min(inner_tol, 1e-8)`) and, for a closed-form LTBS fit, the fit’s inner loop tightened to at least `1e-6` so the standard errors of weakly-identified variances are reproducible. Both tightenings follow the analytic inner gradient rather than the model shape, so a closed-form LTBS fit that also carries `[iov]` takes them too (#486) — its inner loop runs the same `ln(f)` jet and carries the same sensitivity. LTBS combined with **time-varying covariates**, a `TIME`-built-in structural parameter, or an η-dependent `ExpressionScale obs_scale` now also takes the analytic **inner** gradient — the event-driven / static inner walks apply the same `ln(f)` jet last, matching the outer (#486). LTBS × **IOV** is analytic on **both** loops on closed-form models (#486): each walk applies the `ln(f)` jet after its own per-occasion scale quotient, reproducing production’s scale-then-log order — the outer θ/Ω/σ gradient and the inner EBE gradient alike, including combined with an `ExpressionScale obs_scale`. The transform is one per-observation scalar quotient, identical on every stacked axis, so the occasion κ columns carry it exactly as the BSV η columns do. (LTBS × IOV on **ODE** models is analytic on both loops too: the recorder applies the scale and the `ln` in production’s order.)

#### IIV on residual error

On *analytical* (closed-form 1-/2-/3-cpt) models, **IIV-on-residual-error** (`iiv_on_ruv`) is analytic on both loops, including combined with **inter-occasion variability** (the residual-variance scaling `exp(2·η_ruv)` and the `η_ruv` covariance column ride the stacked `[η_bsv, κ]` assembly), with a **custom / time-varying residual-error magnitude** (the magnitude’s direct-θ terms thread the residual-eta `d/R` coupling on the FOCEI outer gradient — non-IOV since \#673, under IOV since \#486, as the κ-augmented residual-eta assembly is dimension-generic), and with **M3 BLOQ** (the censored data term contributes its `η_ruv` first-order column, and the censored second-order cross-terms enter both the inner Hessian and the Laplace `H̃` consistently with quantified rows, at FOCEI order — since \#486); the non-IOV ODE `iiv_on_ruv` × M3 combination is analytic too (since \#623).

#### M3 BLOQ under IOV

**M3 BLOQ combined with inter-occasion variability** is analytic across the full estimator matrix on closed-form models (FOCEI since \#580; non-interaction **FOCE** and the triple **M3 + IOV + `iiv_on_ruv`** since \#591): the censored `−logΦ((LLOQ−f)/√v)` data term and its `f`-derivatives ride the stacked `[η_bsv, κ]` assembly — entering the data gradient, the true inner Hessian, and (since \#486) the Laplace `H̃` at FOCEI order, consistently with quantified rows and exactly as on the non-IOV M3 path. Under FOCEI the inner EBE and the outer θ/Ω/σ gradient match reconverged FD of the censored FOCEI marginal; under FOCE the censored rows leave the augmented Sheiner–Beal marginal and re-enter as the marginal tail probability `−logΦ((LLOQ−f0)/√R̃ⱼⱼ)`, R̃ⱼⱼ = HⱼΣ_bHⱼᵀ + R⁰ⱼ — the **same linearized-marginal moments the quantified rows use** (#646), matching the way Monolix’s linearization likelihood treats censored data — so plain FOCE stays a consistent Sheiner–Beal objective for the whole subject (no silent promotion to FOCEI). FOCEI (a *conditional* first-order method) instead keeps the censored term at the conditional `f(η̂)`/`R⁰`, so FOCE-M3 and FOCEI-M3 are genuinely different optima. FOCEI is the conditional-family method NONMEM’s `METHOD=1 LAPLACE` M3 belongs to (NONMEM cannot run M3 without LAPLACE) — but ferx’s FOCEI drops the `∂²f/∂η²` second-order term that full Laplace keeps, so it matches NONMEM’s Laplace M3 only **up to that FOCEI-vs-Laplace term** (`method = laplace` keeps it). Under a residual variance that depends on the prediction, FOCEI-M3 is biased; see [FOCEI with M3](#focei-m3-prediction-dependent-variance). The ODE engine serves the same combinations, the M3 + IOV + `iiv_on_ruv` triple included.

#### Output scaling

An η-dependent expression `obs_scale` is fully analytic on both loops (since \#486): on *analytical* models the inner EBE gradient applies the η-block of the outer’s scale quotient rule; on *ODE* models the same quotient is applied on the static walk and on the event-driven walk (**time-varying covariates and/or the `TIME` built-in**) — since \#3248 each observation’s divisor at its own record’s covariates and `TIME`, as production evaluates it — and the IOV ODE walk does the same under each occasion’s κ, so IOV + time-varying covariates (and `TIME`) remains analytic since \#590 (combined with LTBS too: the walk applies the scale quotient before the `ln`). A **constant** `ScalarScale` output divisor (`f/k`) is analytic under IOV on **both** engines since \#486 — the trivial covariate/η/κ-independent case of the same quotient: on *analytical* (closed-form) models it divides the final jet uniformly, and on *ODE* models the in-walk readout already divides `p/k` over the stacked dual.

### Analytic scope: dose events

On *analytical* (closed-form 1-/2-/3-cpt) models, **modeled-duration/rate doses** (`RATE=-1`/`-2` → `D{cmt}`/`R{cmt}`) are analytic on both loops since \#486, closing the largest closed-form-vs-ODE gap (the ODE path had it via \#530/#635): the modeled infusion window resolves from the PK parameters, so the infusion *end* is a moving boundary in `D`/`R` that the event-driven walk carries exactly — to second order — via the dual window length (the sign-mirror of the dose-*start* lagtime handling), for **non-IOV and IOV** (each occasion resolves its own window from the per-occasion PK jet, including a κ-coupled modeled slot), on both the outer θ/Ω/σ gradient and the inner EBE η-gradient. Modeled-dose × **steady state** is analytic too (#486): the closed-form dual SS equilibration threads the modeled-window jet `(rate, dur)` into each cycle’s active/quiet split, so the moving infusion-end flows through the SS trough exactly as it does through the current pulse (matching the ODE path). A **rate-defined** (`RATE=-1`) infusion under `F ≠ 1` is analytic too (the event walk carries the bioavailable window length as a moving boundary in `F`, as on the ODE path).

On *analytical* (closed-form) models, an **estimated lagtime** (`ALAG`/`LAGTIME`) is analytic on both loops even when the subject also carries **inter-occasion variability**, **time-varying covariates**, or a **`TIME`-dependent** structural parameter (#486). Previously any of those routed the subject to the event-driven walk, which declined a lagtime and dropped the whole fit to finite differences — so an everyday oral model with a lag and IOV never got its exact gradient. The walk now threads each dose’s *arrival* `t + ALAG` as a **moving boundary** carried in the dual sub-interval lengths, which is the same mechanism the modeled infusion *end* already used: because the closed-form flow is analytic in the interval length, the bolus saltation falls out to all orders and no explicit saltation term is injected (the ODE path must inject one only because its RK45 timeline is `f64`). This covers a lag that varies **per occasion** (a κ on the lag: each occasion’s doses arrive at their own offset) and a **fixed-duration infusion** under a lag (whose window end rides the arrival). A reset, covariate change or observation landing exactly on a lagged arrival, and two moving boundaries on one instant, are served too: each break keeps its own jet and a coincident group is crossed together. A **steady-state infusion under an estimated lag** is analytic on the walk as well: the dual walk seeds the record at the phase `II − ALAG` and carries the earlier pulses still infusing past the record as windows whose ends move with the lag, as the value walk does (#2786). **Steady-state dosing combined with an EVID 3/4 reset** is analytic on the closed-form engine too (#486): dose superposition genuinely cannot express it — an SS dose folds in an infinite periodic history that the reset truncates — but the event-driven walk can, and production already computes exactly these subjects with the `f64` instance of that same walk, so the dual walk simply mirrors it.

On ODE models the event-driven dual walk (since \#439) is analytic for **bolus** dosing — with or without **time-varying covariates**, the `TIME` built-in, and **IOV** — and now also covers an **estimated lagtime** (bare `LAGTIME`/`ALAG` or per-compartment `ALAG{n}`, injected as an event-time saltation), **finite-duration infusions**, **modeled-duration/rate doses** (`RATE=-1`/`-2` → `D{cmt}`/`R{cmt}`, whose infusion window is a moving boundary in the modeled parameter carried by a rate-off saltation — analytic since \#530, and combined with **IOV** since \#486, where each occasion resolves its own window from the per-occasion PK jet, including a κ-coupled modeled slot), **EVID 3/4 resets**, and **EVID=2 covariate-only breakpoints** on **both** the non-IOV and IOV ODE paths (κ fixed at zero on the IOV path), for both the outer θ/Ω/σ gradient and the inner EBE η-gradient (since \#449/#590/#486).

A **time-varying-covariate + `init(...)`** ODE model is analytic, with the initial state seeded at the subject’s first-record covariate snapshot (matching production, \#486) — including combined with a reset, an estimated lagtime, a finite infusion, an input-rate forcing, steady state, or a modeled dose.

### Analytic scope: absorption and steady state

A built-in **absorption input-rate forcing** (`igd`/`transit`/`weibull`/`first_order`) combined with an **EVID 3/4 reset** or **time-varying covariates** is analytic since \#486: the reset case threads the tracked `reset_floor` into the shared forcing helper, and the TV-cov case builds each dose’s forcing constants once, from its own dose record’s PK jet (#1569). Combined with an **estimated lagtime**, `igd`/`transit`/`first_order` are also analytic since \#486 — the continuous `∂R_in/∂lag` flows through the walk’s dual time-after-dose, and the forcing’s onset at the dose’s lagged arrival is injected as an exact rate-on saltation. A `weibull` or `transit` bolus is analytic under a compartment or per-route lag for every shape, including `β < 1` / `n < 1` where the onset is singular: the segment after a moving onset starts from the state at the true onset, and a Weibull with `β < 1` is integrated as the absorbed mass (a state shift by the closed-form not-yet-absorbed fraction). An *infusion* into a `weibull` or `transit` kernel under an estimated lag is analytic for every shape as well: its convolved input carries the kernel’s CDF, singular at the lagged onset and again where the window ends, and the segment after each is anchored at the true boundary so the kernel is read at an age with no jet. **`zero_order(dur)`** is also analytic combined with **time-varying covariates** or an estimated **lagtime** since \#486: the event-driven walk now carries its moving-boundary window (delivered as a per-segment constant, with rate-on / rate-off saltations at the moving window start / end — the rate-off using the general `g⁻ − g⁺` saltation so a covariate that varies across the window end is exact). Because the IOV walk is the *same* event-driven walk, **every input-rate kind the non-IOV walk carries is analytic under IOV too** (#486): the smooth densities `igd`/`transit`/`weibull`/`first_order`, the moving-window `zero_order`, and any composition (`mixed`, `parallel`) — each forcing’s rate/window is rebuilt from its dose’s own occasion-seeded PK jet, so κ rides through. Compartment-indexed bioavailability `F{cmt}` and lagtime `ALAG{cmt}` are analytic under IOV as well (the walk resolves each dose’s own compartment slot).

An **infusion into a built-in absorption compartment** is analytic on both loops, including when its window start or end moves (a rate-defined infusion under an estimated `F`, a modeled `RATE`/`D` dose, a compartment or per-route lag): the infusion is delivered through the convolved `R_in_inf`, whose kink at the window end (and at a moving onset) is crossed as a moving boundary. A **steady-state (`SS=1`) dose into a built-in absorption compartment** is analytic on both loops and both engines since \#835: the closed-form periodic steady-state trough `u_ss = (I − M)⁻¹·b` is carried over the dual type (its implicit-function derivative rides the same linear solve), so `first_order`/`transit`/`igd`/`weibull` SS absorption gets exact FOCEI gradients — including under IOV, where the SS-dosed occasion’s κ enters the trough and later occasions’ κ enter the forward walk. The only input-rate holdouts under IOV are a **steady-state** dose into a `zero_order` **window** or combined with an absorption **lagtime** — the zero-order window’s periodic-window equilibration and the SS+lagtime pre-arrival seed are not yet carried through the kernel (both are rejected upstream with a clear error rather than silently mis-served). **Steady-state (`SS=1`) dosing** is analytic too (#473), including combined with a **modeled-duration/rate dose**, a **rate-defined infusion under `F ≠ 1`**, or an **estimated lagtime** (each closed by \#486 — see [Steady-state dosing](../model-file/steady-state.llms.md)); SS combined with an RHS reading a clock (`TIME`/`T`/`TAFD`/`TAD`, lagged or not) is analytic too; a `TAD`-only RHS under unlagged SS dosing is analytic.

### Known FD fallbacks

The route is resolved per subject and per feature; anything below stays on central finite differences (correct, just slower). Each entry is described in full in the scope sections above.

| Feature / combination | Engine | Loops on FD | Why |
|----|----|----|----|
| a TTE hazard built through the Rust API without a compiled program | both | both | no dual-evaluable hazard program to differentiate |
| a hand-built `CompiledModel` (Rust API) with no compiled individual-parameter program | both | both | `recorder_in_scope` is false: nothing to record |

Since the adjoint gradient (#486), LTBS × IOV on ODE models, a rate-defined infusion under `F ≠ 1`, the M3 × IOV × `iiv_on_ruv` triple’s inner gradient, an SS dose into a clock-reading RHS, a reset or covariate change on a moving boundary, coincident moving boundaries, and models past the forward provider’s old `θ + η` size caps are analytic: the recorder has no θ, slot or random-effect limit. The TTE, binary and CTMM endpoints — drug-driven hazards and generators and IOV included — and a `[mixture]`’s outer gradient under IOV or a block Ω are exact too; they used to be differenced on every loop. On a joint PK-TTE model the ODE-accumulated hazard term is exact for every subject the dual walks serve — a steady-state dose, a lag, a modeled dose or a `TIME`-reading `$PK` included: the hazard solve then takes the event-driven walk, with `$PK` read per record (#1920) and every dose quantity at its own record, as production’s hazard solve does. An SDE `[diffusion]` model is exact on every route too, a modeled `RATE`/`D` dose and a rate-defined infusion under an estimated `F` included: the filter’s moving window end carries its derivatives through the mean solve and the covariance quadrature.

A **steady-state dose into a `zero_order` window** and a **steady-state dose combined with an absorption lagtime** are not on this list because they are not served at all: both are rejected upstream with a clear error rather than silently falling back.

An `input_rate` forcing combined with an SDE `[diffusion]` block is not a fallback: it is rejected (`E_ABSORPTION_DIFFUSION`). IIV-on-residual-error combined with **M3 BLOQ** is analytic on both loops on ODE models too (`ode_iiv_on_ruv_with_m3_and_closed_form_ss_with_lag_are_analytic`).

### The FD Jacobian of an integrated model

The objective’s $H = \partial f / \partial \eta$ comes from an exact Jacobian wherever one serves the model. Otherwise, under `gradient = fd` or for a model the recorders decline, it is a central difference. Integration error reaches that difference as error divided by the step, and from there the determinant term, so it raises the objective at an unchanged mode and residuals.

So on a model with an integrator, $H$ is differenced with a step of `1e-3` per unit of $1 + |\eta|$, at no looser than `ode_reltol = 1e-8` / `ode_abstol = 1e-10`, with a step budget 32 times `ode_max_steps`. A closed form keeps a step of `1e-6`. Predictions and the EBE search stay at the fit’s tolerance, so a fit’s cost barely moves: $H$ is built once per subject per objective, not per inner step. This pass runs on a fit already that tight too, at the fit’s own tolerances. If it gives a non-finite $H$, leaves a segment unfinished, or force-accepts a step at the minimum step size, it is redone at the fit’s own settings with the same step, and `W_FD_JACOBIAN_NOT_TIGHTENED` reports how many subjects that happened to at the final estimates, counting every class that contributes to a `[mixture]` subject. A redo earlier in the fit is not reported, since the OFV does not read that $H$. A subject with no Gaussian rows (doses only, or count, TTE or categorical rows only) has an $H$ with no rows: it takes no pass and is never counted (#3245).

Measured on an 8-state neutropenia model with an `if` in `[odes]`, 5112 subjects, FOCEI, `maxiter = 0`, macOS arm64 ([\#2701](https://github.com/FeRx-NLME/ferx-core/issues/2701)). The analytic route scores the same model at −5732.82, and NONMEM 7.5.1 at −5790.14 with its own EBE modes:

| `ode_reltol` / `ode_abstol` | FD route before | FD route now |
|-----------------------------|-----------------|--------------|
| `1e-4` / `1e-6` (default)   | −4283.31        | −5743.79     |
| `1e-6` / `1e-8`             | −617.77         | −5722.75     |
| `1e-9` / `1e-12`            | −5724.52        | −5738.92     |

The spread that remains is the fit’s own tolerance acting on predictions and on which EBE mode a subject lands in. It is not specific to the FD route. A state far below `ode_abstol`, as in `log(state + c)` at its floor, has no usable derivative on any route.

### The FD gradient of the EBE search

The EBE search takes an exact gradient of the inner objective wherever the recorders serve the subject. Under `gradient = fd`, or for a subject they decline, it takes a central difference. An adaptive integrator does not solve two nearby points with the same step sequence, so their values differ by up to about `ode_reltol` for reasons unrelated to $\eta$. A step of `1e-7` reads that jump as slope, and the search stops short of the mode wherever the jump is larger than the true slope.

So on a model with an integrator, the search differences with a step of `1e-3` per unit of $1 + |\eta|$ at the default `ode_reltol = 1e-4`, the step the [FD Jacobian](#fd-jacobian-tolerance) uses. At a tighter tolerance the step shrinks as `ode_reltol^(1/3)`: truncation error grows as the square of the step and integration noise as its inverse, so the best step follows the cube root of the noise. At a looser tolerance the step stays at `1e-3`; that direction has not been measured on a fit. A model on the exact matrix-exponential path (`ode_method = linear`, or `auto` on an affine `[odes]` block) keeps a step of `1e-7`, because its solve has no step sequence to jump between. A closed form keeps it too, except where a transit or inverse-Gaussian absorption subject is solved on its ODE twin. That solve integrates, so it takes the integrating step; no measurement above covers that case. An IOV search with μ-referencing scales the step by $|\eta|$, not by the μ-shifted coordinate it searches over.

The integrating step assumes an integration error of about `ode_reltol`. Where a solve behind the difference stops at its step budget (`ode_max_steps`) before the end of a segment, that does not hold, and the gradient at that point uses the `1e-7` step ([\#3145](https://github.com/FeRx-NLME/ferx-core/issues/3145)). This is reached mostly on outer line-search trials the EBE guard goes on to reject, including in fits whose inner gradient is otherwise exact.

Measured on the full-TMDD model of [\#2845](https://github.com/FeRx-NLME/ferx-core/issues/2845), 30 subjects, FOCEI, `maxiter = 0`, at 25 values of `TVKON` from 1.300 to 1.348, macOS arm64 ([\#2868](https://github.com/FeRx-NLME/ferx-core/issues/2868)). Each cell is the worst distance from the analytic route’s objective at the same settings:

| `ode_method`, `ode_reltol` / `ode_abstol` | step `1e-7` (before) | integrating step (now) |
|----|----|----|
| `rodas4`, `1e-4` / `1e-6` (default) | 2.0 | 0.0059 |
| `rodas4`, `1e-5` / `1e-8` | 0.57 | 0.0011 |
| `rodas4`, `1e-6` / `1e-9` | 0.0007 | 0.0007 |
| `rk45`, `1e-4` / `1e-6` | 109.3 | 0.125 |
| `auto`, `1e-4` / `1e-6` | 19.9 | 0.0093 |

Where the search stalls it also costs more, because it keeps iterating on noise: under `rk45` the 25 points took 54 s against 68 s, and the other rows took the same wall. On `examples/warfarin_sde` (macOS arm64, every θ scaled by 0.90 to 1.10) the step makes no difference: seven starts at the default tolerance and six at `1e-6` / `1e-8` ending at the same OFV in a median 0.998 and 1.001 of the old wall.

### Moving boundaries and one-sided derivatives

A moving boundary — a lagged dose arrival, the rate-on of a lagged infusion, an infusion or zero-order window end — is **not a data record**, so it supplies no parameters of its own: it subdivides the interval that the next record terminates, and every piece of that interval runs on that record’s snapshot (#1073). A boundary falling *strictly inside* a record interval therefore has the same covariate snapshot on both sides, and the covariate field jump that used to be injected there is simply absent. Any forcing that straddles the instant — another dose’s infusion, a zero-order window, a built-in `R_in` — is still carried in both velocities, so the rate and mass jumps stay exact.

#### A record landing exactly on the boundary

A record landing exactly on the boundary is the one place the derivative really is two-sided: the value stays continuous, but the field assignment flips as the boundary sweeps through the record, so the two one-sided derivatives differ by a finite amount and a central finite difference returns their average, which is neither. The walk returns a one-sided derivative rather than declining, and — since \#1068 — it returns the branch its own event ordering implements, because both sides of the boundary read **one** snapshot. Which branch that is follows from where the boundary sorts against a co-timed record: a dose arrival, a lagged infusion’s rate-on, a built-in absorption onset and a per-route `lag=` onset all sort *before* the record, so they report the limit from below (in a closed-form model, a lagged bolus that arrives on another dose’s row sorts after that row and reports the limit from above); an infusion or zero-order window end sorts *after* it, so it reports the limit from above. The rule is uniform across the four onset sites by construction rather than by coincidence — a `first_order(ka=KA, lag=LAG)` forcing and an otherwise identical unlagged one take different timeline events, and reporting opposite branches for them would be a difference of bookkeeping rather than of model. Before \#1068 the arrival arms mixed two records at that one instant — the pre side from the co-timed record, the post side from the next one — which attributed a *stationary* field jump to a *moving* boundary and returned a value outside both one-sided limits (measured 0.89 % on `∂f/∂η_lag`, first order, on a multi-dose subject; invisible on a single-dose one, where the state at the arrival is zero and the spurious term is multiplied away). A second moving boundary colliding with the arrival (#1076) and an input-rate onset’s field jump (#1069) are exact for the same reason the interior case is, and were re-measured at 4.6e-9 and 5.9e-9 respectively.

#### A non-autonomous RHS across a moving boundary

The saltation each moving boundary used to inject carried only `J·f` of `ẍ = ∂f/∂t + J·f`, so a field with explicit time dependence left its `½(∂f⁻/∂t − ∂f⁺/∂t)` curvature term uncarried (#1075). On an `[odes]` RHS reading `TAD` under an η-carrying lagtime this was measured at 2.9e-1 on `∂²f/∂η_ALAG²`, and it reached the FOCE/FOCEI outer gradient through `∂log|H̃|/∂η`. Since \#2093 every moving boundary is crossed by flowing the state over the boundary’s (dual) shift on either side of the switch, with every clock the RHS reads (`TIME`/`T`, `TAFD`, `TAD`) shifted with it. The term is carried exactly, to every derivative order the covariance step and Laplace need: the `TAD`-under-lag gradient now matches reconverged FD to the reference’s own noise (8.8e-6, from 1.3e-4 before), and a `TIME`- or `TAFD`-reading RHS has an exact R-matrix and Laplace gradient across the lag.

#### Sampling exactly on a moving dose boundary

With a modeled `RATE=-1`/`-2` dose the infusion window end moves with the estimated `D{cmt}`/`R{cmt}`, and an observation may sit exactly on it (sampling at end-of-infusion is a normal design). The prediction is **kinked** in `D` at that point: just above the coincidence the infusion is still running at the sample, so only the rate `amt/D` matters; just below it the dose has finished and a decay term appears. The two one-sided slopes therefore differ, and no two-sided derivative exists — a central finite difference returns their *average*, which corresponds to neither branch. ferx returns the **one-sided** derivative — specifically, the derivative of the branch its own event ordering already uses to define the *value* at that instant (an infusion at its end is still contributing; a dose at its arrival has landed). Both engines agree: the ODE path injects the standard jump/saltation term at the event, and since \#486 the closed-form path reaches the identical value by stepping the read-out state back across the zero-length window between the sample and the boundary. The same applies to a sample landing on a **lagged dose arrival**.

The practical consequence is that at *exactly* such a coincidence an analytic gradient and a finite-difference gradient will not agree: a central difference averages across a branch switch the model does not actually make there (and across a *bolus* arrival it would return an enormous value, since it straddles a jump). That is a property of the model, not a defect, and it is transient in a fit — the lagtime and `D` are estimated, so they only sweep past a fixed sample time momentarily.

### Model-size and readout scope limits

Since the adjoint (#2093) model size is not a limit on the analytic route. Its cost does not grow with the number of θ, so neither the θ count nor the number of individual parameters is capped, and a Form-C `[scaling] y = <expr>` readout is recorded like any other. Nor is the number of random effects of one subject, counting the stacked `[η, κ₁…κ_K]` under IOV: the recorders run at the subject’s own width, so a subject with 50 η is as exact as one with 3 (it was capped at 48, 24 for Laplace’s exact anchor and 8 for its exact R-matrix, before \#2786).

Before \#2093 the forward sensitivity provider had model-size caps instead: `θ + η` at 24 on the ODE and output-scaling paths and 32 on the closed-form event walk (raised from 16 and 24 in \#486), an individual-parameter limit of 12 on the cheaper ODE walk (#1661), and the inner/outer split of the `θ + η` cap (#1804). A mid-sized covariate model could cross them by adding one covariate and silently drop to finite differences.

### Non-finite individual objectives

If the EBE search wanders into a region where the individual NLL evaluates to a non-finite value (for example, an ODE model whose integration blows up at extreme $\eta$), that point is treated as the worst possible objective rather than aborting the fit. The subject is reported as non-converged and estimation continues for the remaining subjects.

### Runaway EBEs are re-checked (#958)

A subject’s inner search can be led somewhere its own objective does not actually have a minimum, and then stop there: once the steps are noise rather than descent the objective stops improving and the gradient norm plateaus, which is exactly what the convergence test looks for. The usual cause is a **finite-difference** inner gradient on an objective whose value carries the ODE solver’s local error. That error is normally far below the signal being differenced, but a prediction driven toward zero under a proportional error model has its residual variance clamped to the floor, and the resulting `(y − f)² / R` term amplifies solver noise by many orders of magnitude — enough for the FD gradient to come back with the wrong sign. No FD step size repairs that: too small and it is noise, too large and it truncates on a very curved objective.

So whenever the returned η̂ sits further than about ten prior standard deviations per random effect from the prior mean (measured as `ηᵀΩ⁻¹η`, the prior’s own metric), the inner loop re-solves derivative-free from the prior mean and keeps whichever point has the **lower** objective. The check can only improve the objective — a genuinely extreme EBE that a derivative-free search cannot beat is the objective’s own minimum and is returned unchanged — so fits whose inner loop was already right are unaffected.

The practical guidance is unchanged: leave `gradient_method` at its default `auto`. The analytic route differentiates the *same* integration it predicts from, so it has no differencing step to be swamped and is immune to this failure mode; `gradient_method = fd` on a model with near-zero predictions is accuracy-limited by `ode_abstol`, not by the step size.

### Gradient accuracy vs cost (reconverged EBEs)

By default the population gradient holds each subject’s EBEs ($\hat\eta$) and FOCE Hessian fixed while perturbing the population parameters — the *fixed-EBE* gradient. This is cheap, but it omits the response of the inner solution to $\theta$ and $\Omega$. On well-conditioned problems that omitted term is negligible and a gradient optimizer matches the derivative-free `bobyqa` (see [Outer Optimizers](../estimation/optimizers.llms.md)). On **ill-conditioned** problems it is not: the omitted term is what separates a true descent direction from a flat-looking plateau, and `slsqp` stops at an OFV far above the `bobyqa` optimum (such a stop is now [re-run on an unbiased gradient](../estimation/optimizers.llms.md#fixed-ebe-stop-verified) before it is reported converged) — which is exactly why the default `optimizer = auto` falls back to `bobyqa` on the FD-only fits where this bias bites.

Set `reconverge_gradient_interval = 1` (in `[fit_options]`) to re-solve the inner EBE loop at every finite-difference perturbation, recovering the full surface. This costs roughly **5–6×** per gradient — reserve it for fits whose OFV looks suspiciously high. IOV models (`kappa`/`block_kappa`) always reconverge, so the setting is a no-op there; it only changes non-IOV fits. Models with an `[event_model]`, `[binary_model]` or `[markov_model]` endpoint and random effects take the exact marginal gradient, which carries the omitted term — there a bias, not a negligible correction ([\#1778](https://github.com/FeRx-NLME/ferx-core/issues/1778); see [TTE: the outer gradient](../estimation/tte.llms.md#outer-gradient-reconverged)).

To amortize that cost, `reconverge_gradient_interval = N` reconverges only every `N`-th gradient evaluation and uses the cheap fixed-EBE gradient in between — the periodic correction is often enough to keep the optimizer off the plateau at a fraction of the always-on cost. The default `0` disables reconverging entirely (cheap fixed-EBE gradient).

Every perturbed point of a reconverged gradient starts its inner solve at the EBEs of the base point, $\hat\eta$ and (under IOV) each occasion’s $\hat\kappa$, and re-solves at an inner tolerance of at most `1e-7`, tighter than the default `inner_tol = 1e-5` ([\#2261](https://github.com/FeRx-NLME/ferx-core/issues/2261)). The reason is that a probe starting at the base mode starts within a loose tolerance of its own mode. Its solve can then stop almost where it began, and the difference loses part of the EBE response it exists to capture. Measured against an `inner_tol = 1e-12` reference, the worst relative gradient error on the `nested_levels_3` anchor falls from $9.2 \times 10^{-4}$ to $1.2 \times 10^{-5}$. The same tolerance covers the per-subject salvage gradients, the reported final gradient of a derivative-free fit and the AGQ finite-difference score. The covariance step keeps `cov_inner_tol`: tightening it there moved no standard error measurably.

**Validation** — cefepime pediatric population PK, 2-compartment IV infusion, combined error, no IOV (5937 subjects / 17380 observations). All ferx rows use FOCEI and the same likelihood convention, so OFVs are directly comparable:

| Configuration                                    |        OFV | Wall time |
|--------------------------------------------------|-----------:|----------:|
| `slsqp` (fixed-EBE gradient)                     |     68,252 |     390 s |
| `slsqp` + reconverge every 10 (`interval = 10`)  |     66,118 |     633 s |
| `slsqp` + reconverge every 5 (`interval = 5`)    |     66,056 |   1,004 s |
| `slsqp` + reconverge every eval (`interval = 1`) | **65,485** |   1,871 s |
| `bobyqa` (derivative-free)                       |     65,598 |     315 s |
| ferx OFV evaluated at NONMEM’s final estimates   |     67,514 |         — |

The fixed-EBE gradient stalls `slsqp` ~2,650 OFV units above `bobyqa`. Reconverging the EBEs on every gradient evaluation closes the entire gap and reaches an optimum marginally below `bobyqa`’s — and below the point NONMEM converged to (NONMEM’s estimates score 67,514 under ferx’s likelihood), confirming the stall was a gradient-bias artifact, not a worse model.

A larger `reconverge_gradient_interval` trades that accuracy back for speed: reconverging every 5th or 10th gradient still closes ~80% of the stall, but the OFV degrades monotonically as the interval grows (the cheap fixed-EBE gradients in between bias the direction enough that `slsqp` declares convergence slightly early). On this problem every interval setting is dominated by `bobyqa` on *both* OFV and wall time — which is why the default `optimizer = auto` selects `bobyqa` on FD-only fits like this one. The reconverged-`slsqp` path earns its keep when a gradient optimizer is required (e.g. parameter count high enough that derivative-free search scales poorly, or downstream tooling that consumes the optimizer’s gradient).

#### The step of a small θ

A small identity-packed θ (declared at $0 < |\theta_0| < 1$) is stepped relative to $|\theta_0|$ ([\#2187](https://github.com/FeRx-NLME/ferx-core/issues/2187)). That is the right step when the objective’s sensitivity scales as $1/\theta_0$, e.g. a volume written `TVV/k`. It is the wrong step when the sensitivity is O(1), e.g. a covariate exponent declared near 0: the probes move too little for their re-solves to follow, so they stop inside the inner tolerance and the difference is that of a part-reconverged objective. Which case a coordinate is in cannot be read off the model, so ferx measures it ([\#2406](https://github.com/FeRx-NLME/ferx-core/issues/2406)). It re-solves that coordinate’s probes a second time, at a hundredth of the tolerance, and keeps the step only when the two differences agree to $10^{-5}$ relative and the difference’s numerator clears about $\sqrt{\varepsilon}\,|f|$. That is the noise floor of a re-solved objective: the inner solve resolves η only to about $\sqrt{\varepsilon}$, while the marginal’s $\log\det H$ term reads that η error at first order. Below it a re-solve can stop where the first one did, and the two differences agree because neither measured anything. Otherwise the step grows ×10, at most to the step a θ declared at 1 takes, and the tighter difference is used. Growth stops early once the tighter difference moves, from one step to the next, by more than a hundred times the two steps’ disagreements between the two tolerances. Such a move is the larger step’s own truncation error, not resolution, so the smaller step’s difference is kept. A re-solve that falls back to Nelder–Mead or does not converge counts as a disagreement. When that happens at every step, nothing was measured, and the first step’s difference is kept. A step whose probe goes missing, e.g. one through `V ≤ 0`, keeps what the smaller steps measured. On the first 8 subjects of `data/two_cpt_oral_cov.csv`, with an exponent `BETA` on CRCL added to `examples/two_cpt_oral_cov.ferx` and declared at $10^{-4}$, the reconverged gradient’s relative error in `BETA` falls from $2.8 \times 10^{-3}$ to $5.8 \times 10^{-9}$, at 20 re-solves of the population instead of 2. A `TVV/k` volume is accepted at its first step. At its stationary point (the estimate), its gradient is too small for either test to pass, and growth stops on the truncation test at the second step. It keeps the first step’s difference, as close to the exact gradient as the ungated step. Without that stop the step grew until truncation made the difference pass: 2550× worse on a scaled-volume fixture. Every other coordinate is stepped exactly as before. The covariance step’s finite-difference R-matrix runs the same test on each such θ’s diagonal entry, re-solving at a hundredth of `cov_inner_tol`, and takes the pairs that θ enters at the grown step. On the same model at its estimate with `BETA` declared at $10^{-4}$, the finite-difference SE(`BETA`) is $4 \times 10^{-5}$ relative from the analytic R-matrix’s, where it was 96% off. Since [\#2678](https://github.com/FeRx-NLME/ferx-core/issues/2678) the same gate also serves the reconverged finite-difference score of an AGQ or Laplace subject the adjoint declines, and the profiled covariance step’s structural stencils, the population’s and a declined subject’s own. Since [\#3096](https://github.com/FeRx-NLME/ferx-core/issues/3096) it also serves the profiled level blocks’ θ steps (`Bᵢ`) and a `[mixture]` model’s `gradient = fd` outer gradient, whose cold re-solves were 46% off on a covariate exponent declared at $10^{-6}$. An AGQ or Laplace subject’s score is declined, as before, only when a probe at the coordinate’s first step goes missing, or when its difference overflows ([\#3097](https://github.com/FeRx-NLME/ferx-core/issues/3097)): one that goes missing at a larger step keeps what the smaller steps measured.

## FOCE vs FOCEI

### Standard FOCE

Uses linearized predictions around the EBEs:

$$f_0 = f(\hat{\eta}) - H \hat{\eta}$$

where $H$ is the Jacobian matrix $\partial f / \partial \eta$. The per-subject objective is:

$$\text{OFV}_i = (y - f_0)^T \tilde{R}^{-1} (y - f_0) + \log|\tilde{R}|$$

where $\tilde{R} = H \Omega H^T + R(f(\eta{=}0))$. The residual variance $R$ is evaluated at the **population prediction** $f(\eta{=}0)$ — matching NONMEM’s `METHOD=1` (no `INTER`) semantics — not at the linearized point $f_0$. On a nonlinear model (e.g. oral absorption) the linearization $f_0 = f(\hat\eta) - H\hat\eta$ can extrapolate to a near-zero or negative concentration where the true typical-individual prediction is healthy; evaluating a proportional variance $(f\sigma)^2$ there collapses the weight and makes the objective multimodal with an indefinite covariance. $f(\eta{=}0)$ is always physically sensible, so FOCE+proportional converges deterministically and matches NONMEM FOCE. Additive error is unaffected ($R$ does not depend on $f$).

#### How $\tilde{R}^{-1}$ is formed

$\tilde{R}$ is $n_{obs} \times n_{obs}$ but its random-effect part $H\Omega H^T$ has rank $n_{eta}$, so the inverse is normally taken in the low-rank (Woodbury) form, which factorizes an $n_{eta} \times n_{eta}$ matrix instead. That identity is *subtractive*, and it loses significant digits in proportion to how far $R(f(\eta{=}0))$ sits below $H\Omega H^T$. The two are evaluated at different points — $R$ at the typical individual, $H$ at the subject’s own $\hat\eta$ — so a subject whose typical prediction has decayed onto the residual-variance floor ($10^{-12}$; a proportional error model at a steady-state trough, for instance) while its own prediction has not can drive that ratio past $10^{13}$, at which point the low-rank inverse has no accurate digits left and the analytic FOCE gradient it feeds is wrong rather than merely imprecise.

ferx therefore bounds the conditioning *before* inverting, from a quantity the low-rank form already computes ($1 + \mathrm{tr}(\Omega H^T D^{-1} H)$, $D = \mathrm{diag}(R)$), and falls back to the observation-sized factorization of $\tilde{R}$ itself — stable in exactly that regime — whenever the bound is exceeded. The choice is per subject and per evaluation, affects only floating-point accuracy and not the model, and well-conditioned subjects keep the fast path. There is no user-facing setting: the switch is automatic.

The low-rank form is written in its $\Omega$-normalized spelling ($\Omega = LL^T$, factorize $I + L^T H^T D^{-1} H L$) so that the matrix actually factorized is the one the bound covers; factorizing $\Omega^{-1} + H^T D^{-1} H$ instead would inherit the conditioning of $\Omega$, which a near-rail `block_omega` correlation degrades independently of the bound. Without the check a fit reaching that regime stalls far from the optimum and reports `converged = false` ([\#1498](https://github.com/FeRx-NLME/ferx-core/issues/1498)).

### FOCEI (Interaction)

Uses individual predictions directly without linearization. ferx-core implements the Laplace approximation form from Almquist et al. (2015):

$$\text{OFV}_i = (y - \hat{f})^T V^{-1} (y - \hat{f}) + \hat{\eta}^T \Omega^{-1} \hat{\eta} + \log|\tilde{R}|$$

FOCEI is more accurate when the residual variance depends on the predicted value (proportional or combined error models), because it captures the interaction between random effects and residual error.

> Almquist, J., et al. (2015). *Comparison of maximum a posteriori and conditional likelihood estimation in the FOCE method.* PAGE 24, Abstr 3516.

### FOCEI with M3 under a prediction-dependent variance

**Do not combine `method = focei` with `bloq_method = m3` when the residual variance depends on the prediction**: proportional, combined, or any error model whose variance changes with $f$. Use AGQ (`method = laplace` with `n_agq > 1`) instead. Plain `method = laplace`, which is how NONMEM runs M3, removes the OFV error but underestimated ω² on the design below. With additive error the censored curvature stays positive and this bias does not arise; on that design, whose prediction is linear in η, FOCEI coincided with Laplace. `ferx check` and `fit()` report this combination as `W_FOCEI_M3_PREDICTION_DEPENDENT_VARIANCE`. It also fires for `gn` or `gn_hybrid` with interaction, and for `focei` with `n_agq > 1`, whose quadrature grid is scaled by the same inner Hessian. The estimator fix is open in [\#2647](https://github.com/FeRx-NLME/ferx-core/issues/2647).

FOCEI weights each quantified row in the inner Hessian by its expected curvature, and each censored row by its observed curvature $-\partial^2 \log\Phi(z)/\partial f^2$, with $z = (\mathrm{LLOQ} - f)/\sqrt{R(f)}$. When $R$ grows with $f$, that curvature turns negative once the prediction is above the LLOQ. At a proportional CV of 0.3 and LLOQ 3.5 it is 0.422 at $f = 3$, −0.013 at $f = 4$ and −0.11 at $f = 5$ and 6. A negative weight shrinks the inner Hessian, so the FOCEI Gaussian is too wide: ω² is biased up and the OFV down.

Measured in ferx (#2647): $y = \theta + \eta + \varepsilon$, θ = 5, ω² = 1, 100 subjects with 4 observations each, 10 simulated datasets per condition. Each entry is the mean difference from a `laplace` fit with `n_agq = 21` of the same dataset, with the range over the 10 datasets.

| condition | method | ω² | ΔOFV |
|----|----|----|----|
| proportional CV 0.3, LLOQ 3.5 (22 % censored) | `focei` | +8.6 % (+2.2, +14.5) | −15.3 (−18.8, −11.1) |
| same, censored curvature floored at 0 (prototype) | `focei` | +7.7 % | −13.7 |
| same | `laplace` | −9.7 % | +1.3 |
| same draws, uncensored | `focei` | +0.3 % | +3.2 |
| additive SD 1.5, LLOQ 3.5 (23 % censored) | `focei` | −0.3 % | +0.1 |
| additive SD 1.5, LLOQ 5 (50 % censored) | `focei` | −1.7 % | +0.4 |

The uncensored control isolates the censoring: it removes the ω² bias and the OFV deficit. Flooring the censored curvature at zero removes little of the bias, because most of it comes from mixing observed curvature on censored rows with expected curvature on quantified ones. On this small design `laplace` itself underestimates ω²; AGQ with `n_agq = 11` agreed with `n_agq = 21` to within 0.005 OFV and 0.02 % in ω².

Not yet measured: `iiv_on_ruv` with additive error (its censored cross terms mix observed and expected curvature the same way), and `focei` with `n_agq > 1`. SAEM’s estimates are not affected. Under `saem_ofv = focei` its reported OFV is the FOCEI-M3 marginal and carries the same deficit, and the warning fires with an OFV-only message; the default `saem_ofv` (NONMEM’s SAEM objective), `agq` and `imp` are not affected, unless their read-out fails and the fit falls back to the FOCE/Laplace OFV, which it reports in a separate warning. Under multiple endpoints the warning fires when any endpoint’s variance depends on the prediction.

## Optimizer Options

The outer optimizer is configured independently of the estimation method. See **[Outer Optimizers](../estimation/optimizers.llms.md)** for a full description of all available algorithms (SLSQP, BOBYQA, trust-region, BFGS, L-BFGS, MMA) and guidance on when to use each.

Set via `[fit_options]`:

    [fit_options]
      method    = focei
      optimizer = slsqp    # override the default (auto)

## Global Search

Enable gradient-free pre-search to help escape local minima:

    [fit_options]
      method        = foce
      global_search = true
      global_maxeval = 2000

The pre-search uses NLopt’s CRS2-LM algorithm (Controlled Random Search) to explore the parameter space before handing off to the local optimizer. The number of evaluations auto-scales with model complexity if `global_maxeval` is not set.

## Covariance Step

When `covariance = true`, ferx-core computes the variance-covariance matrix of the parameter estimates (the **R-matrix**: the inverse observed Fisher information) at the converged solution. This provides:

- **Standard errors (SE)** for all parameters
- **Relative standard errors (%RSE)** for assessing estimation precision
- **Omega SEs** via delta method from the Cholesky parameterization

The analytic R-matrix shares one row-by-row pass across all of its directions on the Gaussian diagonal-error rows of FOCE, FOCEI, Laplace and AGQ, and, since [\#3638](https://github.com/FeRx-NLME/ferx-core/issues/3638), on M3-censored rows under every one of these except plain FOCE (whose censored rows read the marginal variance, not a row-local term). IIV on residual error (`iiv_on_ruv`) takes it under FOCEI and the Gauss-Newton-anchor Laplace, without censored rows: the rows gain a lane for the residual random effect. The standard errors agree, to rounding, with those of the general path, which covers the remaining residual-error classes.

### Which stage runs it, and when it does not run at all

In a method chain the covariance step runs **once**, on the last stage that estimates — a trailing evaluation-only stage (`imp_eval_only`, `agq_eval_only`) reads out a likelihood at fixed parameters and does not take ownership of it. Recomputing the step after every stage would pay for it several times over for one reported result ([\#615](https://github.com/FeRx-NLME/ferx-core/issues/615)).

Bayesian estimation is the one method that never runs it: `method = bayes` reports posterior credible intervals from the sampled chain, not Hessian standard errors, so ferx disables the covariance and SIR steps for it. That makes all six covariance keys — `covariance`, `covariance_method`, `covariance_fallback`, `analytic_cov_hessian`, `fd_hessian_step`, `cov_inner_tol` — inert when a fit *ends* in `bayes`, and setting one there is reported as such:

    fit option `cov_inner_tol` configures the post-fit covariance step, but this fit
    ends in Bayesian estimation, which reports posterior credible intervals instead of
    Hessian standard errors and runs no covariance step, so it has no effect.

Where the Bayes stage falls in the chain is what decides this, not its presence: `method = [bayes, focei]` ends on FOCEI, which runs the step and consumes every one of those keys, so no notice is issued. `method = [focei, bayes]` does not.

Every other estimator — FOCE, FOCEI, Laplace/AGQ, `gn`, `gn_hybrid`, SAEM, IMP, IMPMAP, VI — runs the covariance step and honours all six keys. They are framework-level for that reason, rather than listed per method ([\#956](https://github.com/FeRx-NLME/ferx-core/issues/956)).

### How the Hessian is built

The covariance is `2·H⁻¹`, where `H` is the Hessian of the objective. There are two routes to `H`, and both produce the same object — the observed information at the converged point.

#### Sensitivity assembly

The **analytic R-matrix** (`analytic_cov_hessian = true`, the default since [\#436](https://github.com/FeRx-NLME/ferx-core/issues/436)) assembles `H` exactly, differencing nothing. Since \#486 it is the adjoint gradient’s identity one order up: at the mode, `Ψ = F − wᵀ∇_η l` (`w = H⁻¹∇_η F`) is stationary in `η`, so the profile Hessian is the second derivative of that one scalar along the mode’s tangent directions, `Uᵀ∇²Ψ U` with `U = [I; dη̂/dx]`. It is assembled by forward over reverse through the same recorder the gradient uses, with the predictions carrying an inner η-dual for `∂f/∂η` (and `∂²f/∂η²` under Laplace’s exact anchor). Three structural facts keep it cheap ([Why the assembly is cheap](#why-the-assembly-is-cheap), [\#2980](https://github.com/FeRx-NLME/ferx-core/issues/2980)). All passes run at the converged point, with no inner re-solve and no finite-difference step.

Event times that move with the parameters are inside it too: an estimated `LAGTIME`, a per-route `lag=`, a modeled infusion duration `D{n}`. The ODE walk crosses each moving event exactly, by flowing the state over the event’s (dual) shift on either side of the switch. That keeps the third-order derivatives the R-matrix needs exact, not only the gradient’s. So is an `[odes]` `if` whose switching time moves with a parameter (#2649; see [ODE models](../model-file/ode-models.llms.md)).

For IOV, the random-effect axes include every occasion’s κ, while each shared IOV covariance entry remains one population parameter. Diagonal and correlated IOV blocks are supported; [the validation results](../estimation/agq.llms.md#covariance-validation) include a NONMEM R-matrix comparison.

Its scope is the adjoint’s: every model a recorder serves, for FOCE (its frozen-variance mode included), FOCEI, Laplace and AGQ under either anchor. That covers IOV, M3 censoring, LTBS, observation scaling, Form-C readouts, `[initial_conditions]`, `iiv_on_ruv`, correlated and custom-magnitude residual error and FREM, and the TTE, binary and CTMM endpoints (at any random-effect width). A FOCE/FOCEI mixture takes an exact R matrix of the mixture marginal; a mixture under Laplace or AGQ keeps the stencil below, as does `gradient = fd`, which opts out of analytic derivatives. The scope is applied **per subject**, not to the population as a whole ([\#1514](https://github.com/FeRx-NLME/ferx-core/issues/1514)). The observed information is the sum $\sum_i R_i$, and every term in it is the second derivative of one subject’s own marginal, so a subject the analytic assembly declines is finite-differenced on its own — from the same objective, at the same converged point, warm-started from the same modes — while every other subject keeps its exact term. That is a different operation from averaging two approximations of one matrix: each term here estimates itself, which is how the fit-side gradient has assembled the population since [\#466](https://github.com/FeRx-NLME/ferx-core/issues/466). What licenses the decomposition is that both halves of the covariance objective are per-subject: the EBE reconvergence warm-starts every perturbed point from the *fit’s* modes, a constant across the stencil, so $x \mapsto \hat\eta_i(x)$ is a deterministic per-subject map; and the population marginal is a sum over subjects.

Two limits on the salvage. A **model-level** exclusion — `gradient = fd`, `analytic_cov_hessian = false` — is not per-subject and still returns the whole fit to the stencil. And when **at least half** the population declines, the whole-population stencil is taken instead of salvaging: the win comes from an analytic majority carrying the cost, and at parity there is none. On a 56-subject FOCEI ODE fit where all 56 declined, rebuilding the matrix as 56 per-subject stencils cost +4% wall for cells identical to 7 significant figures.

The measured effect where it does apply: on a 55-subject 2-state ODE FOCEI fit with 13 free parameters, one out-of-scope subject cost **23.4 s** of covariance under the old all-or-nothing rule and **2.0 s** under the salvage — 11.5× on the step, −38% total wall, with estimates and OFV identical to every printed digit. On warfarin, forcing one subject in ten to decline moves the standard errors by **8.4e-5** relative, against a **2.7e-4** gap between the whole-population FD and whole-population analytic routes the code already ships as interchangeable. A fit that salvages any subject reports a `W_COV_ANALYTIC_SALVAGE` note naming them. Everything outside the scope keeps the stencil below, subject to numerical convergence and step-size limits.

##### Why the assembly is cheap

- **The prediction plans are linear in their input tangents.** Each runs once per subject along its own input axes — the random effects, plus any θ not carried by the mu fold below — and every direction’s tangents are combinations of those runs, as are the second-order terms seeded with the likelihood’s adjoint.
- **A mu-referenced θ moves the predictions as a random effect does.** A θ that reaches the likelihood only through exclusive lines `P = g⁻¹(μ(θ) + η)` is folded onto the η axes along `∂μ/∂θ`, with the curvature of `μ` added back exactly; the fold checks itself on each subject and declines where the model reads θ another way. It holds under **inter-occasion variability** (each occasion’s κ adds on the same link scale, and the check runs at every occasion’s κ) and under **time-varying covariates** for the θ whose `∂μ/∂θ` is the same at every record, such as a typical value, while a covariate effect, whose direction changes from record to record, keeps its own axis. A mu line that reads the `TIME` built-in, or a subject with more than 512 distinct (covariate state, κ) points to check, keeps every θ on its own axis.
- **The likelihood reads its rows through a few aggregates.** FOCE, FOCEI, Laplace and AGQ (either anchor) depend on the observations only through sums such as `Σℓ`, `Σ ℓ′·G` and `Σ α·GGᵀ` (per quadrature node, `Σℓ` at the node’s predictions), so the rows are evaluated once per subject and only a small program over the aggregates is differentiated along the directions.

Every compiled kernel carries one tangent: a kernel’s code grows with its width while the calls that pay for compiling it shrink, and the arithmetic is the same however the directions are split.

##### Moving dose events

Where an axis moves a dose event — an estimated lag, a `zero_order` duration, `F` on an infusion — the step is bounded further, so that no observation, `EVID=2`, reset or dose record changes sides of the event between the two points of the pair: the subject’s events are enumerated by the ODE engine’s own break-time builder at both perturbed points and the step is shrunk until the pair is clear. Before that bound, `SE(TVLAG)` on a lagged-dose fixture moved 27 % with the step. A subject whose mode sits exactly on a moving event — a corner minimum of the inner objective, which a lagged arrival at a dense early sample does produce — has no third derivative there and declines to the per-subject salvage above rather than differencing across the corner ([\#1505](https://github.com/FeRx-NLME/ferx-core/issues/1505)).

#### Finite-difference fallback

The **finite-difference stencil** is the fallback, and remains the only route for every model outside that scope. Two details make its SEs match NONMEM’s `$COVARIANCE`:

1.  **The EBEs are reconverged at every perturbed point.** Like NONMEM’s covariance step, ferx re-solves the inner conditional-estimation loop (warm-started from the converged EBEs) at each finite-difference point. Holding the EBEs fixed omits the response of the conditional optimum to the population parameters, which gives a Hessian with the wrong curvature — indefinite even on well-conditioned surfaces such as warfarin — and was the source of the spurious eigenvalue clipping in issue [\#129](https://github.com/FeRx-NLME/ferx-core/issues/129).
2.  **The Hessian is a reconverged second difference of the objective** (issue [\#209](https://github.com/FeRx-NLME/ferx-core/issues/209)): a 3-point diagonal / 4-point off-diagonal difference of the marginal OFV, with the EBEs reconverged at every perturbed point. Because it re-evaluates the full marginal end-to-end (recomputing `a = ∂f/∂η` and the `log|H̃|` EBE-response at each point), it captures the complete curvature with no envelope approximation and no held-fixed `a`, and serves FOCE, FOCEI and IOV — and additive/proportional/combined error — uniformly. An earlier release also offered a `covariance_ofv_hessian = false` path that took a central difference of the *analytical* population gradient (`2·n_free` gradient evaluations instead of `~2·n_free²` objective evaluations); that stencil was a-fixed and only exact to first order in the `log|H̃|` term (it carried a ~9% TVKA bias and could explode SEs at non-converged points), so it was removed in [\#639](https://github.com/FeRx-NLME/ferx-core/pull/639) — the reconverged-OFV difference is now the sole stencil.

#### Scaling and mode convergence

The factor of two is because the objective is `−2·logL`: its Hessian is twice the observed information, so the covariance needs `2·H⁻¹` to be on the right scale. It applies to the analytic route as well — the per-subject assembly returns `∂²Fᵢ/∂x²` with `OFV = 2·Σᵢ Fᵢ`, so the population sum is scaled by two before inversion. (Omitting that scale is silent: the matrix stays symmetric and positive-definite, and every SE comes out inflated by exactly `√2`.)

Both routes reconverge the EBEs at `cov_inner_tol` before doing anything else. The stencil needs it at every perturbed point; the analytic assembly needs it once, at the converged point, because its envelope and EBE-response terms are derived under stationarity (`∂lᵢ/∂η|_η̂ = 0`) — a mode left at the fit’s looser `inner_tol` would contaminate the Hessian with the residual inner gradient.

The covariance objective is `2·pop_nll` for **both** FOCE and FOCEI — the Ω penalty is already inside each per-subject marginal and must not be added again. FOCEI’s Almquist–Laplace marginal carries `η̂ᵀΩ⁻¹η̂ + log|Ω|` explicitly; FOCE’s Sheiner–Beal marginal carries it through `R̃ = HΩHᵀ + R` (equivalent by the Woodbury identity). An earlier version added the Ω prior a second time on the FOCE path, double-counting Ω and under-stating the FOCE omega SEs by ~31% — fixed in issue [\#243](https://github.com/FeRx-NLME/ferx-core/issues/243).

For a mixed block + diagonal Ω, the structural-zero cross-block off-diagonals (which are not estimated) are excluded from the covariance parameter set like FIX parameters; otherwise their flat Hessian diagonal aborts the step. (The same \#243 change exposed and fixed this for both FOCE and FOCEI.)

### NONMEM cross-check

On `data/warfarin.csv` (10 subjects, 1-cpt oral, proportional error), ferx’s converged fit against NONMEM 7.6.0 `$COVARIANCE MATRIX=R` at NONMEM’s MLE (`nonmem_anchor/wf_{focei,foce}_cov_{r0,r12}.ctl`: the MLE printed to six significant figures, `MAXEVAL=0`), at the default precision and at `SIGL=12` ([\#2201](https://github.com/FeRx-NLME/ferx-core/issues/2201)). ferx reaches NONMEM’s OBJ to 1e-6 in both methods. **FOCEI** (`$EST METHOD=1 INTER`, OBJ −286.0042):

| Parameter | ferx SE | NONMEM `MATRIX=R` | rel. diff | NONMEM `MATRIX=R SIGL=12` | rel. diff |
|----|----|----|----|----|----|
| TVCL | 0.007097 | 0.007097 | −0.00% | 0.007098 | −0.01% |
| TVV | 0.2401 | 0.2401 | −0.01% | 0.2401 | −0.01% |
| TVKA | 0.1486 | 0.1487 | −0.02% | 0.1488 | −0.12% |
| PROP_ERR (SD) | 0.0008354 | 0.0008355 | −0.01% | 0.0008356 | −0.02% |
| ω²(CL) | 0.01279 | 0.01279 | +0.01% | 0.01279 | +0.01% |
| ω²(V) | 0.004305 | 0.004306 | −0.01% | 0.004306 | −0.01% |
| ω²(KA) | 0.1504 | 0.1504 | +0.01% | 0.1504 | +0.00% |

and **FOCE** (`$EST METHOD=1`, no `INTER`, OBJ −280.3595; ferx’s OFV has equalled NONMEM’s since \#1722 froze the EBE search’s residual variance at $f(\eta{=}0)$):

| Parameter | ferx SE | NONMEM `MATRIX=R` | rel. diff | NONMEM `MATRIX=R SIGL=12` | rel. diff |
|----|----|----|----|----|----|
| TVCL | 0.006628 | 0.006628 | −0.00% | 0.006626 | +0.02% |
| TVV | 0.2340 | 0.2341 | −0.00% | 0.2341 | −0.00% |
| TVKA | 0.1245 | 0.1245 | +0.01% | 0.1250 | −0.44% |
| PROP_ERR (SD) | 0.0009416 | 0.0009415 | +0.00% | 0.0009419 | −0.03% |
| ω²(CL) | 0.01280 | 0.01280 | −0.00% | 0.01280 | −0.00% |
| ω²(V) | 0.004298 | 0.004298 | +0.00% | 0.004298 | +0.00% |
| ω²(KA) | 0.1608 | 0.1608 | +0.01% | 0.1608 | −0.02% |

(macOS arm64 and Linux aarch64 give the same gaps to the digits shown.) The IOV fit (`data/warfarin_iov.csv`, κ on CL, FOCEI, OBJ 308.8305) agrees as closely: worst gap −0.31% against the default precision and +0.85% against `SIGL=12`, both SE(TVKA); κ²(CL) within 0.02%. All three are guarded by `tests/warfarin_covariance_nonmem.rs` against the `SIGL=12` column, with bands set from the measured worst gaps: 0.2% (FOCEI), 0.7% (FOCE) and 1.5% (IOV). Before \#2201 the anchors read NONMEM 7.5.1 at default precision with a 20% band (40% on κ, whose two fits then sat at different optima).

Here the default-precision column is the closer one. `SIGL=12` moves NONMEM’s θ SEs, SE(TVKA) most, away from both its own default and ferx’s analytic R; the Ω SEs barely move. ferx’s reconverged finite-difference R agrees with its analytic R to 2e-4, and a tighter `$ESTIMATION SIGL=12` leaves NONMEM’s numbers unchanged. The gap is therefore NONMEM’s finite-difference error at the smaller step. (Before \#1722 the FOCE column was off by up to 6% — ω²(KA) 0.1510 — because the covariance step linearised around EBEs NONMEM does not use. A FOCE fit with proportional or combined error now takes the FD covariance stencil; see [Where the residual variance is taken](#inner-loop-residual-variance).)

#### Compare against `$COV SIGL=12`, not the default

NONMEM builds its R-matrix by finite differences, at a precision `$COVARIANCE` inherits from `$ESTIMATION` unless `SIGL` is set. At the default that matrix can be up to 27% off its own `SIGL=12` result **at the same optimum** (ETA_SP below; the table compares ferx against each column), so a gap between ferx’s and NONMEM’s SEs is not evidence against either until NONMEM’s side has been re-run at a higher `SIGL`. On the nested-levels anchor (`nonmem_anchor/nested_levels_3*`, three variability levels, FOCEI; [\#2177](https://github.com/FeRx-NLME/ferx-core/issues/2177)), both NONMEM runs converge to the same OBJ, 107.04357104523862, and differ only in `$COV` (and a dropped `$TABLE`):

| Parameter | ferx SE (analytic R) | NONMEM `MATRIX=R` | rel. diff | NONMEM `MATRIX=R SIGL=12` | rel. diff |
|----|----|----|----|----|----|
| TVEMAX | 2.977 | 2.362 | +26.1% | 2.957 | +0.67% |
| ED50 | 5.863 | 5.138 | +14.1% | 5.803 | +1.02% |
| ω²(sponsor) | 0.05712 | 0.07262 | −21.3% | 0.05713 | −0.02% |
| σ² (ADD) | 0.02621 | 0.03253 | −19.4% | 0.02629 | −0.30% |

The other four parameters agree within 1% at `SIGL=12` too. A central-difference Hessian of ferx’s own OFV, re-finding the EBEs at every point, agrees with the analytic R to 2.3e-4, so the default-precision column was NONMEM’s error, not ferx’s. For an SE comparison, set `$COVARIANCE MATRIX=R SIGL=12` (with `$ESTIMATION SIGDIG` unchanged, the optimum does not move). `SIGL=12` is not uniformly closer, though: on the warfarin anchors above it moves SE(TVKA) by up to 1.2% away from both ferx and NONMEM’s own default, so when the two NONMEM columns disagree, a third computation (ferx’s reconverged finite-difference R, `analytic_cov_hessian = false`) decides which side is wrong. Guarded by `nested_levels_r_ses_match_nonmem_matrix_r_at_sigl12` in `tests/nested_levels_nonmem_anchor.rs` (3% band; it also asserts the default-precision column fails that band).

### Covariance estimator: R, S, or sandwich

By default ferx reports the **R-matrix** covariance `R⁻¹` (the inverse observed information), which assumes the model is correctly specified. `covariance_method` selects an alternative, mirroring NONMEM’s `$COVARIANCE MATRIX=`:

| `covariance_method` | Estimator | NONMEM | Use when |
|----|----|----|----|
| `r` (default) | `R⁻¹` | `MATRIX=R` | Model is well-specified; you want the model-based SEs. |
| `s` | `S⁻¹` | `MATRIX=S` | You want the empirical-information (cross-product) SEs. |
| `rsr` | `R⁻¹ S R⁻¹` | `MATRIX=RSR` | You want SEs robust to model mis-specification (the Huber–White “sandwich”). |

Here `S = Σᵢ gᵢgᵢᵀ` is the cross-product of the per-subject score vectors `gᵢ = d(−logLᵢ)/dθ`: the **total** derivative of subject `i`’s objective, with its EBEs (and κ̂ under IOV) re-estimated at every parameter value. That is what NONMEM’s `MATRIX=S` differentiates. ferx takes it exactly, as the subject’s term of the analytic outer gradient (one adjoint pass per subject), and it is the same row the [Gauss–Newton](../estimation/gauss-newton.llms.md) optimizer builds its BHHH matrix from. Under `gradient = fd`, or for a subject the adjoint declines, it is a central difference of the subject’s objective with the EBEs re-solved at each point ([\#2974](https://github.com/FeRx-NLME/ferx-core/issues/2974)).

Before \#2974 the score held each subject’s EBEs and their linearisation at the estimates (a fixed-mode score). That score is biased at the MLE (`Σᵢ gᵢ ≠ 0`, because holding η̂ drops the response of the FOCEI `log|H̃|` term), so `s` and `rsr` differed from NONMEM’s by an amount more subjects do not shrink: up to 25% on the anchors below, and 14% (`s`) and 36% (`rsr`) on the [mixture anchor](../estimation/mixture.llms.md#against-nonmem). At the MLE of a correctly-specified model the information-matrix equality gives `R ≈ S`, so all three estimators converge to the same SEs; they diverge when the model is mis-specified, where `rsr` is the conservative choice.

    [fit_options]
      method           = focei
      covariance       = true
      covariance_method = rsr

`s` and `rsr` are available for **FOCEI, FOCE, and IOV** fits. `s` builds no `R` (#1803): `S⁻¹` reads only the per-subject scores, so it needs a full-rank `S` and nothing else, and it costs one pass over those scores instead of the `2n²` re-converged objective evaluations of `R`’s finite-difference stencil. An `R` with no usable curvature therefore no longer fails an `s` step whose `S⁻¹` exists. `rsr` reads both matrices and still needs a positive-definite `R`.

#### NONMEM cross-check at a common point (S, R, RSR)

`S` contains no `R`, so it is the like-for-like comparison with NONMEM’s `MATRIX=S`: both engines are evaluated at one fixed point, NONMEM 7.6’s own MLE printed to six significant figures (`$ESTIMATION MAXEVAL=0`; ferx `outer_maxiter = 0`), and both re-estimate the EBEs there. Control streams are `nonmem_anchor/wf_{focei,foce,iov}_*.ctl` and their outputs `nonmem_anchor/results/wf_{focei,foce,iov}_*.{ext,nm.json}`, guarded by `tests/covariance_s_nonmem_eval_anchor.rs`. Worst relative SE gap over θ, Ω (and the IOV variance):

| Model | `s` vs `MATRIX=S` | `s` before \#2974 | `r` vs `MATRIX=R` | `rsr` vs default `$COV` |
|----|----|----|----|----|
| warfarin FOCEI | 2.6e-6 | 5.9e-2 | 1.8e-4 | 3.1e-4 |
| warfarin FOCE | 2.3e-6 | 8.8e-4 | 8.7e-5 | 1.5e-4 |
| warfarin IOV (FOCEI) | 8.5e-6 | 2.5e-1 | 3.1e-3 | 6.2e-3 |

NONMEM prints six significant figures, about 5e-6 of rounding, so `s` agrees to NONMEM’s printed precision (on `SE(TVCL)` under FOCEI: 9.296176e-3 against 9.29617e-3, where the fixed-mode score gave 9.846194e-3). The `r` and `rsr` gaps are `R`’s: ferx’s `R` is the exact analytic Hessian, NONMEM’s a finite-difference one.

#### NONMEM cross-check (S / RSR, FOCEI)

Same warfarin FOCEI fit as the `MATRIX=R` table above, with two additional NONMEM covariance runs (`$COVARIANCE MATRIX=S` and `MATRIX=RSR`); SEs are the `.ext` `ITERATION = -1000000001` row ([\#266](https://github.com/FeRx-NLME/ferx-core/issues/266)):

| Parameter | ferx `s` | NONMEM `MATRIX=S` | rel. diff | ferx `rsr` | NONMEM `MATRIX=RSR` | rel. diff |
|----|----|----|----|----|----|----|
| TVCL | 0.009297 | 0.009297 | −3.8e−06 | 0.007097 | 0.007098 | −7.3e−05 |
| TVV | 0.4602 | 0.4602 | +1.5e−05 | 0.2403 | 0.2403 | −3.1e−05 |
| TVKA | 0.2268 | 0.2268 | −1.7e−05 | 0.1487 | 0.1487 | −1.0e−04 |
| PROP_ERR (SD) | 0.001545 | 0.001545 | +6.5e−07 | 0.0007962 | 0.0007962 | −2.0e−06 |
| ω²(CL) | 0.01764 | 0.01764 | −9.1e−06 | 0.01093 | 0.01093 | −4.6e−06 |
| ω²(V) | 0.008287 | 0.008287 | +3.1e−05 | 0.003978 | 0.003978 | +1.4e−05 |
| ω²(KA) | 0.2596 | 0.2596 | −3.6e−05 | 0.1396 | 0.1396 | −1.4e−05 |

Both are ferx’s converged fit against NONMEM’s (Linux x86_64): `s` within 3.6e-5 and `rsr` within 1.0e-4, the residue of the two optima and of NONMEM’s six printed figures. Under the fixed-mode score used before [\#2974](https://github.com/FeRx-NLME/ferx-core/issues/2974), `s` was up to 14% off. Guarded by `covariance_se_matches_nonmem_s_rsr` in `tests/covariance_method_sandwich.rs` (bands 5e-4 for `s`, 1e-3 for `rsr`). The per-subject score `S` is on the `−logL` (NLL) scale and, unlike `R`, carries no factor of two; the close agreement confirms that scaling is correct.

#### NONMEM cross-check (S / RSR, FOCE)

Same warfarin model, `$EST METHOD=1` (no `INTER`), `$COVARIANCE MATRIX=S` and `MATRIX=RSR` ([\#250](https://github.com/FeRx-NLME/ferx-core/issues/250)):

| Parameter | ferx `s` | NONMEM `MATRIX=S` | rel. diff | ferx `rsr` | NONMEM `MATRIX=RSR` | rel. diff |
|----|----|----|----|----|----|----|
| TVCL | 0.008381 | 0.008381 | +3.5e−06 | 0.007569 | 0.00757 | −5.5e−05 |
| TVV | 0.3996 | 0.3996 | −2.1e−05 | 0.2457 | 0.2457 | +2.5e−05 |
| TVKA | 0.1495 | 0.1495 | +2.2e−04 | 0.1328 | 0.1328 | +3.2e−05 |
| PROP_ERR (SD) | 0.001574 | 0.001573 | +1.7e−04 | 0.0009473 | 0.0009472 | +8.5e−05 |
| ω²(CL) | 0.01771 | 0.01771 | +5.3e−05 | 0.01092 | 0.01092 | +5.5e−06 |
| ω²(V) | 0.008387 | 0.008387 | +1.5e−05 | 0.003957 | 0.003957 | +7.8e−06 |
| ω²(KA) | 0.2338 | 0.2336 | +6.4e−04 | 0.1549 | 0.1549 | +4.2e−04 |

Linux x86_64, ferx’s converged fit against NONMEM’s: `s` within 6.4e-4 and `rsr` within 4.2e-4 (up to ~10% under the fixed-mode score before [\#2974](https://github.com/FeRx-NLME/ferx-core/issues/2974)). Guarded by `covariance_se_matches_nonmem_foce_s_rsr` in `tests/covariance_method_sandwich.rs` (bands 5e-3).

Note that ferx defaults to `covariance_method = r` whereas NONMEM’s `$COVARIANCE` default is the `rsr` sandwich; set `covariance_method = rsr` when reconciling SEs against a default NONMEM run.

### Running the covariance step after a fit (`run_covariance`)

The covariance step can also be run as a standalone step against a `FitResult` produced earlier — the covariance-step analogue of [`run_sir`](../estimation/sir.llms.md#running-sir-after-a-fit-run_sir). This is useful when the original fit was expensive and you want to add (or re-run, e.g. with a different `covariance_method`) the covariance step without re-estimating, or when working with a fit loaded from a `.fitrx` bundle.

``` rust
use ferx_core::{fit_from_files, run_covariance, FitOptions};

let mut opts = FitOptions::default();
opts.run_covariance_step = false;               // skip cov during the fit…
let fit = fit_from_files("model.ferx", Some("data.csv"), None, Some(opts.clone()))?;

opts.covariance_method = ferx_core::CovarianceMethod::Sandwich;   // …run it now, as RSR
let fit_with_cov = run_covariance(&fit, None, None, &opts)?;
```

`run_covariance` reconstructs the fitted parameters from the `FitResult`, rebuilds the covariance-step inputs at the EBEs the fit reports, and calls the same FD-Hessian covariance step `fit()` runs inline — so the result matches fitting with `covariance = true`. For a FOCE / FOCEI / Laplace fit from any packed-Cholesky-space outer optimizer (BOBYQA/SLSQP/MMA, BFGS, the trust region) or `gn_hybrid`, the match is **bit-for-bit**, in memory and equally for a fit **reloaded from a `.fitrx` bundle** that `save_fit` wrote ([\#1815](https://github.com/FeRx-NLME/ferx-core/issues/1815)): the fit carries the optimizer’s exact packed vector and `run_covariance` unpacks the same Cholesky factor from it. The vector is reused only when it unpacks bit-for-bit to the fit’s reported estimates, so a fit whose estimates were edited is evaluated where they now say. SAEM, IMP and IMPMAP carry no vector and need none: with the EBE start below they repeat their inline step bit for bit without one. A fit with a [profiled level block](../model-file/parameters.llms.md#profiled-level-blocks) repeats it bit for bit too, in memory and after a reload ([\#2211](https://github.com/FeRx-NLME/ferx-core/pull/2211)): its inline step and `run_covariance` share one implementation, which re-profiles the levels from the reported ones before its Hessians (the exact blocks since \#2109, or the stencil). Before \#2211 the two differed by up to 2.6e-12 on an SE of the converged `mbma_placebo` fit. A FOCE-family fit that has lost its vector, such as a fit rebuilt in R, reconstructs the factor by re-decomposing `fit.omega`, and matches only up to finite-difference noise, which an ill-conditioned ω direction amplifies. The returned `FitResult` is a clone of `fit` with `covariance_matrix`, `se_theta` / `se_omega` / `se_sigma` / `se_kappa`, `covariance_status`, and the condition-number diagnostics refreshed. `run_covariance_step` on the passed options is ignored — calling the function is itself the request.

#### Which EBEs it starts from, per engine

The reported EBEs are the ones the inline step was handed, and they are not always a cold solve ([\#2026](https://github.com/FeRx-NLME/ferx-core/issues/2026)). When the fit’s final cold re-solve scores worse than the EBEs the optimizer minimised against, the `W_EBE_START_DEPENDENT` warning says so and the fit reports the better candidate. `run_covariance` starts from that candidate too, with its `∂f/∂η` rebuilt for `covariance_method = s` / `rsr`, so the bit-for-bit match above holds for such a fit. Before \#2026 it re-solved cold and gave a different covariance.

Pure Gauss-Newton (`gn`), SAEM, IMP, IMPMAP and VI report the EBEs of their own warm-started mode solves, and their inline step starts from those ([\#1847](https://github.com/FeRx-NLME/ferx-core/issues/1847)). These agree with a cold solve to about 1e-7, but not bit for bit. `run_covariance` uses the cold solve only when the reported EBEs and κ̂ are bit-equal to it, and otherwise starts from the reported ones. So per engine:

| Engine | `run_covariance` vs the inline step |
|----|----|
| FOCE, FOCEI, Laplace, `gn_hybrid` | bit for bit (they report the cold solve) |
| `gn`, SAEM, IMP, IMPMAP, VI | bit for bit (they report their own EBEs, and the step starts there) |
| standalone IMP, default options | the inline step fails (`W_COV_NON_STATIONARY_ESTIMATE`) on the bundled examples, and `run_covariance` fails the same way |
| Bayes | no inline step |

Both columns hold in memory and for a fit reloaded from a `.fitrx` bundle that `save_fit` wrote, which stores the EBEs exactly. Before \#1847, `run_covariance` took anything within 1e-6 of the cold solve to be the cold solve, and missed the five warm-started engines by up to 3.5e-7 relative on an SE (Linux, warfarin and `two_cpt_oral_cov`).

#### Failures and inputs

A covariance step that runs but cannot produce a usable matrix (a non-positive-definite or structurally-unusable covariance Hessian) is **not** an error: the returned fit reports `covariance_status = Failed` with a diagnostic in `warnings`, mirroring the inline `fit()` behaviour. `Err` is reserved for input problems — a missing or hash-mismatched model/dataset, a dimension mismatch, or an IOV model supplied without its population.

The second and third arguments (`Option<&CompiledModel>` / `Option<&Population>`) behave exactly as for `run_sir`: `Some(...)` is not hash-checked but must be the fitted model and population, and `None` re-reads from `fit.model_path` / `fit.data_path` with SHA-256 integrity checks that refuse stale source, binding the model from the fit’s `data_bindings`. See [Caller-supplied vs. re-read inputs](../estimation/sir.llms.md#caller-supplied-vs.-re-read-inputs).

Whichever population it runs on, `run_covariance` prepares it the way `fit()` did before scoring it ([\#1783](https://github.com/FeRx-NLME/ferx-core/issues/1783)): it derives the occasions under the `iov_occasion` rule the fit recorded (`dose` or `time(...)`), and log-transforms DV for a `log(DV) ~ ...` model. Before, a derived-occasion fit returned `Ok` with `covariance_status = Failed`, and an LTBS fit returned standard errors 777 times too large.

#### Which settings `run_covariance` uses

Every fit records, in `FitResult::scoring_settings` ([\#426](https://github.com/FeRx-NLME/ferx-core/issues/426)), the settings of the stage that produced the estimates (and ran the inline covariance step): `inner_maxiter`, `inner_tol`, `inner_restarts`, `mu_referencing`, `n_agq`, `inner_optimizer`, `ebe_warm_start`, `gradient_method` and the six `ode_*` solver settings. `gradient_method` is `fd` whenever the fit ran on finite differences (the model file’s `gradient = fd`, `FitOptions::gradient_method = Fd`), so `run_covariance` with default options keeps the finite-difference R-matrix stencil the fit’s own step used, also on a fit reloaded from a `.fitrx`; a passed `fd` still forces it on an analytic fit ([\#1835](https://github.com/FeRx-NLME/ferx-core/issues/1835)). On a `method = [..]` chain that is the last stage that estimates, with its own `inner_tol` (an estimating Laplace stage tightens it to 1e-8). A trailing evaluator (`agq_eval_only`, `imp_eval_only`) does not write it, though the reported OFV may be that evaluator’s. `run_covariance` takes each of these from the record **wherever the passed options hold the default value**, and the passed value otherwise, so `run_covariance(&fit, None, None, &FitOptions::default())` reconverges the EBEs as the inline step did and reproduces a fit that pinned, say, `inner_optimizer = lbfgs`. No other fit in the process can change them. The test is by value, as in [`run_sir`](../estimation/sir.llms.md#which-settings-run_sir-uses): **an explicit default cannot override a non-default record** (`inner_optimizer = auto` on a fit recorded `lbfgs` runs `lbfgs`). To force a default, edit `fit.scoring_settings` or set it to `None` first. A fit with no record falls back to the SIR record’s scoring half when SIR ran, else uses the passed options as given. An override of `inner_maxiter`, `inner_tol` or `inner_restarts` does not change the EBEs the step starts from, which are the fit’s own (see above, \#2026). It changes how the EBEs are reconverged at each finite-difference point, and so the `r` matrix, but `s` and `rsr` still take their scores at the fit’s EBEs.

The settings that define the covariance *step* rather than the objective (`covariance_method`, `fd_hessian_step`, `analytic_cov_hessian`, `cov_inner_tol`) are not recorded and are always the passed ones: on a fit that ran a non-default `covariance_method`, default options compute the default step, a different step rather than a wrong one.

### Hessian regularization

Because the EBEs reconverge, the Hessian is positive-definite on well-conditioned surfaces and no regularization is needed. As a safety net for genuinely ill-conditioned or near-singular problems, ferx-core still inverts via a symmetric eigendecomposition and clips eigenvalues below `max(λ_max · 1e-10, 1e-12)` to that floor before reconstructing `H⁻¹`, adding a warning to `FitResult.warnings`:

    Covariance step regularized: eigenvalue floor applied to FD Hessian
      (1 of 7 free-block eigenvalues clipped; min eig = -3.21e-08, floor = 4.56e-09).
    Standard errors should be interpreted with care.

SEs in the regularised directions are inflated (since `1/λ_clipped` is larger than the would-be true `1/λ`). With the reconverging covariance step this warning should now be rare; if it fires, the surface is genuinely near-identifiable and the SEs in those directions warrant scrutiny. A Hessian whose spectrum is genuinely indefinite — every eigenvalue ≤ 0 — still fails outright with the standard `Covariance step failed` message.

### SIR fallback for non-PD Hessians

When a model is poorly identified or converges to a saddle point, the covariance Hessian — whether `R` came from the analytic route or the FD stencil — can have every free-block eigenvalue ≤ 0, making Hessian inversion impossible. Setting `covariance_fallback = sir` triggers a SIR (Sampling Importance Resampling) run instead of leaving the covariance step as failed:

    [fit_options]
      covariance_fallback = sir

ferx-core constructs a proposal covariance by taking the absolute values of the Hessian eigenvalues, inflating by 4× (heavier tails to account for the non-PD correction), and running the same SIR sampler used by `sir = true`. The result is reported as 95% credible intervals in the fit YAML; `covariance_status` is set to `sir_fallback`.

Use this option when: - The Hessian is non-PD at convergence due to model mis-specification or weak identifiability - You want distributional uncertainty estimates without re-fitting with a more constrained model - You need to proceed to a downstream analysis despite a non-PD Hessian

The SIR fallback inherits all `sir_*` settings (`sir_samples`, `sir_df`, `sir_resamples`, etc.) from `[fit_options]`.

## Convergence

The outer loop terminates when any of: - The gradient norm falls below `outer_gtol` (default 1e-6) - `maxiter` is spent (objective evaluations on the NLopt optimizers, iterations on `trust_region`; [what it counts](../model-file/fit-options.llms.md#maxiter-budget)) - The optimizer reports convergence (NLopt `XtolReached` or `FtolReached`)

The inner loop terminates when the gradient norm falls below `inner_tol` (default `1e-5`, tight enough that residual EBE noise does not perturb the marginal objective the outer optimizer minimises — see [`fit-options.md`](../model-file/fit-options.llms.md#general-options) for tuning guidance) or `inner_maxiter` (default 200) iterations are reached.

### When the optimizer stops without converging

NLopt has a fourth way to stop: a bare `Failure`, which its line search returns when it cannot make progress against the curvature estimate it has built up. That says nothing about *where* the fit is. It comes back both at a finished optimum — the objective is already flat to ~8 significant figures, so no step improves it — and at a point the fit was still descending through.

ferx tells the two apart on the objective trace rather than on the gradient norm, which at these optima still reads O(1): the run must have a **flat tail** (several evaluations since the last real improvement), must have **moved off its initial estimates**, and a **cold re-solve** of the inner loop at the restored best point must reproduce the objective the optimizer saw. All three hold ⇒ the fit converged and is reported as converged ([\#751](https://github.com/FeRx-NLME/ferx-core/issues/751)).

When they do not, the optimizer is **restarted once from the best point it reached** ([\#1277](https://github.com/FeRx-NLME/ferx-core/issues/1277)), on whatever is left of the fit’s `maxiter` budget. It usually costs nothing in the sense that matters: the restart is adopted only if it ends at a **strictly lower** objective, so it can never make a reported fit worse. The one tie it wins is a restart that [the check below](#restart-at-its-own-start) verified as an optimum. On the two-compartment deep-compartment model in `tests/fixtures/two_cpt_dcm_regularized.ferx`, started without an `init` line, L-BFGS quit at evaluation 12 with the trace still falling ~2600 OFV per evaluation; the restart ran to convergence 3886 OFV units lower (3209.81 → −676.77).

Why a fresh start helps depends on which of L-BFGS’s two line-search caps fired. NLopt’s L-BFGS (Luksan’s `plis`) allows ten step reductions and ten extrapolations per line search, and a cap hit on an iteration where the algorithm has just restarted — the first iteration always is one — ends the run with a bare `Failure`, discarding every point accepted on the way. The evaluation-12 abort above is the *extrapolation* cap inside the first line search: the [opening-step rescale](../estimation/optimizers.llms.md#leaving-the-initial-estimates) had shrunk the first gradient by $1.7 \times 10^5$, so every trial point showed a large real decrease next to a tiny predicted slope and the search extrapolated eleven times. No curvature memory exists yet at that point; what the restart does is re-arm that rescale around a gradient that is now O(1). Later in the same fixture the other cap fires — a subject switches EBE mode, the curvature pair goes degenerate, the next direction is ~$10^{17}$ long and ten reductions cannot find a decrease — and there the restart’s fresh curvature memory is what helps.

A gradient-based fit that still ends in a `Failure` says whether the objective **jumps** at the best point ([\#2713](https://github.com/FeRx-NLME/ferx-core/issues/2713)). ferx moves the parameters by `1e-6` down the gradient, re-solves the EBEs at both ends from the same modes, and counts the subjects whose objective changes by more than 0.01. Jumps larger than the remaining descent can stop a line search: on a fit of 5,112 subjects that ended this way, 16 jumped, by up to 2.2. Integration error in `[odes]` can cause them, so a tighter `ode_reltol` / `ode_abstol` may help. If none jump, the warning says so. Quadrature and `[mixture]` fits skip this check.

A restarted fit says so: `FitResult.warnings` carries an `optimizer_health` entry naming the objective and evaluation count it was restarted from, and the run’s own `converged` says how the restart ended. It is not gated on the optimizer — the test is “stopped with a bare `Failure` while still descending”, which SLSQP and the derivative-free methods can also produce, and the strictly-lower rule makes a pointless restart cost one optimization and change nothing.

Three cases are deliberately left alone. A run that spent its `maxiter` budget stops with NLopt’s `MaxEvalReached`, not a `Failure`, and a run that stalls with its budget already spent is not restarted either: the restart runs on the *remaining* budget, so the two legs together are bounded by the `maxiter` you set the way a single run is (NLopt checks the bound between line searches, so a few evaluations of overshoot are possible either way), and a stall that cannot be restarted for lack of budget says so with its own “increase maxiter” warning ([\#1428](https://github.com/FeRx-NLME/ferx-core/issues/1428)). A **cancelled** run is not restarted. And a second stall is reported as a stall: you get `converged: false` and the `Outer optimization did not converge` warning, which is the honest signal and bounds the worst case at two optimizations.

### When no evaluation is feasible

The outer optimizer can also stop having never scored the real objective at all. Every trial it made was rejected — by the [EBE convergence guard](../model-file/fit-options.llms.md#parameter-scaling-and-ebe-convergence), or because the objective came back non-finite — and what the optimizer minimised instead was the guard’s own rejection penalty.

For a **gradient** optimizer that penalty is a quadratic bowl centred on the **midpoint of the declared bounds** in the packed, scaled space the optimizer works in. It has to be: NLopt’s line search interpolates on the value and the gradient together, so a rejected trial has to return a value that integrates the centre-push gradient handed back with it (a flat wall plus a non-zero gradient fails the search outright, [\#486](https://github.com/FeRx-NLME/ferx-core/issues/486)). An optimizer handed nothing but that penalty therefore walks to the box centre and stops there with NLopt `Success`, because the penalty really is stationary at the centre.

The derivative-free `bobyqa` is handed a flat `1e20` wall instead — it asks for no gradient, so there is nothing to integrate — and a flat objective has no centre to walk to. So the midpoint is a property of the *gradient* arm specifically; what the two arms share is everything a reader sees. A BOBYQA run whose every trial is rejected reports `W_NO_FEASIBLE_EVAL`, `converged: false`, and its **starting estimates**, exactly like the gradient arm: the fallback below restores the point the optimizer was handed for every NLopt optimizer, not just the ones that would otherwise land on the midpoint.

Until [\#1617](https://github.com/FeRx-NLME/ferx-core/issues/1617) that came back as a *fit*. The best-seen restore ranked penalties only, so it landed on the centre; the final inner loop re-scored that point into an ordinary finite OFV; and every downstream check read a plausible number. On the issue’s warfarin reproduction at `inner_maxiter = 5`, each θ came back at $\sqrt{\text{lower} \cdot \text{upper}}$ to 3e-9 (`TVCL` 0.1, `TVV` 7.071, `TVKA` 0.7071), each ω at 1 — the middle of the ±6 log rail — and `converged: true`, 500 OFV units from the optimum the same model reaches with the default inner budget.

#### What the warning says

A run with no feasible evaluation now reports `converged: false` with a `Critical` `convergence` warning carrying the `W_NO_FEASIBLE_EVAL` token, and the estimates it reports are the ones it started from rather than the penalty’s minimum. The warning says which of the two ways a trial can be infeasible applied, because the remedies are not the same:

| What the trace says | What to change |
|----|----|
| The EBE guard rejected the trials, with *N* of *M* subjects’ inner loops unconverged | For an integrated (`[odes]`) model, tighten [`ode_abstol`](#no-feasible-evaluation-abstol) first. Then raise `inner_maxiter` so the inner loop can reach the EBEs. Do not switch the guard off (`max_unconverged_frac = 1.0`) to get past it: the objective is then scored away from the modes. |
| Every trial returned a non-finite objective | The guard never came into it. Find the record or parameter that poisons the objective, as for [`W_NONFINITE_OBJECTIVE`](../warnings.llms.md#non-finite-objective). |

A **cancelled** run is not reported this way: its evaluations short-circuit before the feasible-evaluation counter advances, so its trace is infeasible by construction.

#### When the ODE solver is the cause

`ode_abstol` (`1e-6` by default, in the units of the states) is the absolute error the solver may make in each state. A prediction that is not well above it is mostly solver error. Under a residual error that is relative to the prediction that error is not small: a row is scored on its residual divided by an SD that shrinks with the prediction. The individual objective is then noise, and no search can converge on it. The warning counts the rows where this happens: those whose prediction, at the reported estimates with the random effects at 0, moves by more than its residual SD when the solver is tightened.

Small observations are the usual reason, such as late samples after target-mediated clearance. On a simulated TMDD dataset with 36 of 320 values at `1e-6`, 11 of 40 subjects did not converge at the start:

|  | OFV at the start | result |
|----|----|----|
| default | 241.0 | rejected |
| `max_unconverged_frac = 1.0` | 241.0 | ends at −497.7, not converged |
| `ode_abstol = 1e-10` | 599.5 | ends at −174.9, converged |

The lower OFV of the second row is solver noise. Values below the assay’s limit are better declared as [censored](../model-file/bloq.llms.md) or left out: without them the same model fits at the defaults.

#### Reading such a run

A trace can be in **both** rows at once — some trials rejected by the guard, the rest non-finite — and then the warning reports both counts and carries both remedies, because neither reaches the other’s trials: `inner_maxiter` does not make a `NaN` finite, and chasing a poisoned record does not widen the inner budget.

The “increase `maxiter`” advice is withheld, on either row. A run that scored nothing has no fit to tighten and a longer *outer* budget buys only more rejected trials, so when the outer budget is exhausted the usual “increase maxiter for a tighter fit” warning does not appear.

What *does* always accompany `W_NO_FEASIBLE_EVAL` is the generic `Outer optimization did not converge` line, since the run is demoted. What differs by row is whether `W_NONFINITE_OBJECTIVE` joins them. On the **guard-rejection** row the reported OFV is a real objective — the starting estimates, scored by the final inner loop — so it is not a sentinel and that warning does not fire; the number is simply not a minimum of anything. On the **non-finite** row the re-score at the starting estimates is usually non-finite too, and it does. Three warnings then, three different facts: the trace, the verdict, and the number.

Finally, comparing `gradient = fd` against the default can be misleading here, because it also swaps the outer optimizer away from L-BFGS to the derivative-free BOBYQA ([`gradient = fd` moves the optimizer too](../estimation/optimizers.llms.md#gradient-fd-moves-the-optimizer)), and the two then differ in two ways at once. BOBYQA never reports the midpoint, per the flat-wall note above; and on some models its small opening steps keep the inner loop inside its budget where L-BFGS’s first step does not, so it finds feasible trials and the fit comes back looking ordinary. Both measured on [\#1617](https://github.com/FeRx-NLME/ferx-core/issues/1617)’s own reproductions, and they land differently:

- on the two-subject fixture at `inner_maxiter = 3`, the default route reports the midpoint at OFV 24.578 while `gradient = fd` reaches the optimum at −10.403 — a 35-unit gap between two routes on the same model, which is what invites the reader to suspect the analytic gradient when the cause is the optimizer;
- on warfarin at `inner_maxiter = 5`, the default route reports the midpoint at 220.52 and BOBYQA reports a real objective at the *initial* values, −269.95, with `W_STALLED_AT_INIT`.

Neither is a general escape: starve the inner loop harder and BOBYQA is rejected at every trial too, carrying `W_NO_FEASIBLE_EVAL` like any other route.

#### A start rejected cold is re-solved warm

The guard exists to reject a *step*: the optimizer backs away from it to the best point it has. Its very first evaluation has no such point, and the EBE warm-start cache stays at η = 0 until an evaluation is accepted, so a start whose cold inner solve leaves more than `max_unconverged_frac` of the subjects unconverged used to be re-solved cold at every later trial as well — each rejected the same way, the fit walking toward the box centre ([\#2682](https://github.com/FeRx-NLME/ferx-core/issues/2682)).

So when the guard rejects the **first** evaluation on its unconverged fraction, the inner loop is run once more at the same parameters, warm from the EBEs the cold solve just found, and that second solve is what the guard judges. If it is accepted the fit proceeds from it; if it is still rejected, the evaluation is reported exactly as before, from the cold solve. A start rejected because a subject was rejected at its inner start, or because the objective is not finite, is not re-solved. Fits with a profiled θ level block do the same with their first profile solve, re-solving the levels and EBEs from the ones it found. On `examples/two_cpt_oral_cov.ferx` at `inner_maxiter = 3`, 17 of 30 subjects are unconverged from the cold start; re-solved warm, none are, and the start scores −1040.033385, the objective the default inner budget gives it in one cold solve (−1040.033394).

With `verbose = true` a rejected evaluation prints as a rejection, with the count behind it, rather than as the rejection penalty in an `OFV =` line:

``` text
Eval    1: start rejected by the EBE convergence guard (17 of 30 subjects unconverged from the cold start); re-solved warm from its own EBEs: 0 unconverged, accepted
Eval    1: OFV = -1040.033385
```

#### A rejected step stops solving subjects

A trial the guard rejects is scored by its rejection penalty, which depends on the parameters alone, and no gradient pass runs there. So once enough subjects have finished for the rejection to be certain, the rest are not solved ([\#2709](https://github.com/FeRx-NLME/ferx-core/issues/2709)). The rejection is certain once more than `max_unconverged_frac` of the subjects are unconverged, or one is rejected at its inner start. Every value the optimizer receives is the same as with the full pass, so the estimates and OFV are too, bit for bit. Only the fit-level counters below can differ.

Two kinds of evaluation always solve every subject:

- the first evaluation, which the warm re-solve above starts from;
- every evaluation of a run that has not yet had a feasible one, so `W_NO_FEASIBLE_EVAL` still reports the worst unconverged count over full passes.

On a stopped evaluation the fit-level counters `max_unconverged_subjects`, `total_ebe_fallbacks` and `total_ebe_nm_polished` count the subjects that were solved. A stopped evaluation always counts in `ebe_convergence_warnings`. The full pass would instead have been counted as a non-finite objective if its OFV was not a finite number and only the unconverged fraction tripped the guard.

The rejected trials are where this pays: they are often far from the data, where the inner loops are slowest. On nlmixr2data’s `Infusion_2CPTMM` (120 subjects, a two-compartment Michaelis–Menten ODE), one line-search trial puts `TVVM` on its upper bound and leaves 54 of the subjects unconverged. Solving all 120 there took 155 s. With the stop, the whole fit goes from 241.8 s to 114.2 s, with the same fit YAML (Linux x86_64, one thread, no covariance step).

### When the fit ends above its start

The best-seen restore ranks only the evaluations the EBE guard accepted, so a **starting point the guard rejects is never a candidate** for the reported estimates. On a small population one subject is enough: with four subjects, one unconverged inner loop is $1/4 > 0.1$, the default `max_unconverged_frac`. The optimizer is then handed the guard’s centre-push gradient at its very first evaluation, and walks away from the start however good it was ([\#2461](https://github.com/FeRx-NLME/ferx-core/issues/2461)).

The case that found it is the hand-written transit ODE in `tests/transit_analytic_equivalence.rs`, fitted with L-BFGS from the optimum of its `pk one_cpt_transit` twin. On macOS arm64 at `b68c6731` its first evaluation scores that optimum (OFV −228.81) with one of four subjects’ inner loops fallen back to Nelder–Mead, is rejected, and the run walks to the TVNTR log-packing floor at −59.31, 169.5 above its start (the floor escape then restarts it). On Linux aarch64 at the head of \#2460 it reported `converged: true` at −215.687. On Linux x86_64 at `b68c6731` the same start is accepted and the fit stays on it; at `dad870c0` it walks to the floor too, and the floor escape’s restart reported `converged: true` at −191.927, 36.8 above the start — whether the guard fires is that close a call.

It is close because of the ODE solver, not the model spelling: the hand ODE and the shorthand’s ODE twin give identical predictions and identical exact $\nabla_\eta l$. The last observation (96 h) predicts about $10^{-4}$, a state near the default `abstol = 1e-6`, so with proportional error the objective is rough on the scale an inner solve works at. At an EBE the inner loop certified, one subject’s finite-difference curvature is −2189 and its exact $\nabla_\eta l$ 0.36 at the default tolerances, and +2824 and $4 \times 10^{-7}$ at `ode_reltol = 1e-10`, `ode_abstol = 1e-12` (macOS). The same roughness is why some subjects decline the outer gradient at their EBE on this fit (the exact $H$ there can be indefinite) and are [served at a re-solved EBE](#declines-at-a-non-pd-inner-hessian).

A fit that reports an objective materially above the one its first evaluation scored is therefore **not reported as converged**. It carries a `Critical` `convergence` warning with the `W_ABOVE_START` token, giving both objectives, and — when the guard rejected the start — how many subjects’ inner loops did not converge there and the `max_unconverged_frac` they were measured against. “Materially” is the plateau check’s own bound, $10^{-3}\,(1 + |\mathrm{OFV}_{\text{start}}|)$, so a fit started at its optimum may end a solver’s noise above it and keep its verdict. Both objectives carry any prior or covariate-network penalty, as the optimizer ranked them. A start at which a subject was rejected outright is not compared: its objective was scored on a placeholder EBE.

The check is per fit, not per optimizer run. A restart — from a stall, a basin shift, or the log-packing floor — starts from a point the fit has already walked to, often far above the user’s start, so it is measured against the **fit’s** first evaluation, never its own: the restart above was adopted because it beat the floored run, and was still 36.8 above where the fit began. In a chained fit (`method = [foce, focei]`) each stage is its own fit for this purpose: it is measured against its own first evaluation, at the previous stage’s estimates, not against your initial values. The check covers the FOCE-family NLopt outer loop and the outer loop of a fit with a [profiled level block](../model-file/parameters.llms.md#profiled-level-blocks) (#2519). There both objectives are the profiled one, the levels solved at the point: the start’s is what `maxiter = 0` reports, plus any covariate-network penalty. On the profile tests’ MBMA fixture with `inner_maxiter = 2`, the guard rejects the start (OFV 26.47) and the run ends at 66.02, which is now reported not converged. `gn` and `gn_hybrid` need no check: a trust-region step is kept only when it lowers the objective, the FOCE-I polish only when it ends below the GN result, and a start probe only when it beats the start, all on the penalized objective. On `two_cpt_oral_cov` with `inner_maxiter = 2` the polish found no feasible evaluation and scored the GN endpoint at 166.42, above the start’s −740.45, so it was discarded (#2519).

On that transit fit, `max_unconverged_frac = 0.3` lets the optimizer rank the start: the same L-BFGS fit then stays at OFV −228.8107 (macOS), reported with `W_STALLED_AT_INIT`, which is the honest verdict for a fit handed its own optimum.

#### When the start cannot be scored

A profiled fit’s first evaluation can fail outright instead of being rejected: its profile solve needs the subjects’ inner loops, and with too small an `inner_maxiter` it returns no objective at all. Such a start is **re-scored once**, at your starting estimates, as an evaluation-only run at the default `inner_maxiter = 200`, and the fit is held against that ([\#2619](https://github.com/FeRx-NLME/ferx-core/issues/2619)). The `W_ABOVE_START` message then says the start failed at your `inner_maxiter` and names the budget it was re-scored at. On the MBMA fixture above with `inner_maxiter = 1` the start fails, the re-score gives 26.47 (the same at budgets 3, 50 and 200), and the run ends at the same 66.02 as with `inner_maxiter = 2`, so it is now reported not converged too.

The start is left unscored, and not compared, when it fails at `inner_maxiter` of 200 or more (a re-score would repeat the same solve), when the re-score fails as well, and in an evaluation-only fit. The unprofiled loop never needs this: an inner loop that runs out of iterations still scores, and the guard rejects the start as above.

### When Ω converges next to singular

A fit can converge to a genuine local minimum while a lower one exists at a different *population* mode, for example with the inter-individual variability carried by a different parameter. The EBE checks of [the final inner loop](#final-inner-loop) cannot see this, because the EBEs are not what moved. The one sign ferx reads is an estimated Ω correlation at the edge of the positive-definite cone: when a converged single-start `foce`, `focei`, `laplace`, `gn` or `gn_hybrid` fit ends with an estimated (not fixed, not structural) correlation at `|ρ| ≥ 0.99`, ferx **refits once** from the fit’s own θ and σ with the model’s initial Ω, without the covariance step ([\#3366](https://github.com/FeRx-NLME/ferx-core/issues/3366)). When that refit reaches an OFV more than 0.5 below the reported one, the fit carries `W_LOWER_OPTIMUM_FOUND` and its status reads `CONVERGED WITH ISSUES`. The message gives the refit’s OFV and every estimate a restart needs (θ, the whole Ω, Ω_IOV, σ and residual correlations), and the warning’s `details` carry the same values as JSON (`refit.theta`, `refit.omega`, `refit.sigma`, …). The reported estimates are not replaced and `converged` is not changed: the message is for you to refit from those values, or with `n_starts > 1`, and compare. A refit within 0.5, or one that fails, is noted at `Info` as `W_LOWER_OPTIMUM_NOT_FOUND` (same code, `lower_optimum_probe`), so a run says that it checked; the status is unchanged. Under a covariate-network penalty (`nn_l2` / `nn_smooth`) the two fits are compared on the penalized objective they both minimised, as multi-start ranks its starts. The 0.5 sits above the 0.33 OFV that `bobyqa` starts on one optimum were measured apart, so a derivative-free stop short of the same optimum does not warn.

A multi-start fit (`n_starts > 1`), a method chain and a `[mixture]` model are not probed: the first already compares starts, the probe would restart only the chain’s last stage, and the restart does not carry a mixture’s per-class Ω. The refit’s cost, one more fit without the covariance step, is paid only when the trigger fires, and is not counted in the reported wall time. It can exceed the fit’s own: on the synthetic fixture of `tests/lower_optimum_probe.rs` the fit takes 0.8 s and the refit 5.4 s (macOS arm64, one thread), and on the melphalan model below 1.1 s and 0.4 s.

The probe is a single restart, not a search: on that fixture, with `inner_optimizer = lbfgs`, the refit lands 0.19 below the fit (a note), while the lower optimum sits 3.2 below it. A clean note is not proof that no lower optimum exists.

On a melphalan two-compartment ODE model (68 subjects, 221 observations, block Ω on CL, V and V2; macOS arm64):

| Run                                             | OFV       | ω²(V) | ω²(V2) |
|-------------------------------------------------|-----------|-------|--------|
| ferx from the model’s initial values            | 2686.6707 | 0.185 | 0.423  |
| the probe’s refit                               | 2685.9107 | 0.357 | 0.187  |
| NONMEM 7 FOCEI, stopped at its evaluation limit | 2686.2386 | 0.360 | 0.183  |

The first run converges with ρ(η_CL, η_V) = 0.999 and the variability on V2, and now warns; the refit carries it on V, with ρ ≈ 0.86. ferx scores NONMEM’s final estimates at 2686.2388, so the three runs share one objective: NONMEM was on its way into the lower basin.

## Warm Starting

The inner loop warm-starts EBE estimation from the previous outer iteration’s EBEs. This significantly reduces computation time, especially in later iterations when parameters change slowly.

The warm start is taken from the **best point seen so far**, not from whatever the optimizer evaluated last ([\#1290](https://github.com/FeRx-NLME/ferx-core/issues/1290)). That distinction matters because the individual objective can be multimodal: a trial step the line search is about to reject may land somewhere the inner loop solves into a different, worse basin, and if those EBEs were carried forward, every later evaluation would inherit them. The starting point would then re-evaluate *worse* than it did a moment earlier — an objective that moves under the optimizer’s feet, which no line search can descend. Anchoring the warm start to the incumbent keeps the objective at the incumbent reproducible; evaluations that do not improve on it leave the cache untouched.

### Predicted warm starts

A step of the outer optimizer moves every subject’s mode, and an inner solve started at the incumbent’s EBEs stops on the old mode’s side of the new one, a tolerance away. That error is not noise: it moves with the step, and the quasi-Newton update reads it as curvature of the objective. So under FOCE and FOCEI each evaluation starts its inner solves at the modes *predicted* for its own point, $\hat\eta^{0} = \hat\eta + (d\hat\eta/dx)(x - x_0)$ (Almquist et al. 2015, Eq. 48), with $x_0$ the incumbent ([\#2549](https://github.com/FeRx-NLME/ferx-core/issues/2549)).

The mode response $d\hat\eta/dx = -H^{-1}\,\partial(\nabla_\eta l)/\partial x$ is exact, and it comes from the outer gradient’s own recording: one more sweep per random effect, formed only on the evaluations that become the incumbent, whose modes the next evaluation starts from. The prediction is a start, not an answer: every subject is still solved to `inner_tol`. The prediction is taken whole: $d\hat\eta/dx$ is the mode’s exact derivative (the implicit function theorem), so the start is accurate to second order in the outer step and the inner solve corrects the rest. No bound on the step is applied: each bound that was measured lost outer iterations on some model: a cap of two prior standard deviations, damping by the Newton decrement (which measures how far the mode moves, not how wrong its prediction is), and choosing per evaluation between the predicted start and the previous mode, which breaks the start’s smooth dependence on the parameters, the smoothness the predictor exists to give the outer optimizer.

Under inter-occasion variability the mode is the joint one, $z = [\hat\eta, \hat\kappa_1,
\dots, \hat\kappa_K]$, and all of it is predicted ([\#3711](https://github.com/FeRx-NLME/ferx-core/pull/3711)): $dz/dx = -H^{-1}\,\partial(\nabla_z l)/\partial x$ with $H$ the Hessian over $\eta$ and every occasion’s $\kappa$. Predicting $\hat\eta$ alone would not do: when a population parameter moves, $\hat\eta$ and the $\hat\kappa_k$ share the change between them, and a start with one moved and the other left behind is off the mode by the whole of that share. The price is one more sweep of the gradient’s recording per occasion effect. On simulated FOCEI fits with 100 subjects and eight occasions the work fell by 26% (closed form) and 28% (ODE), and by 25% with 63 random effects per subject, at the same objective.

A long line-search trial can extrapolate a subject’s start far from its mode; the inner search walks back on its own (from $\eta = \pm 1000$ on a warfarin subject it returns the solve from the mode to $10^{-13}$). Only a start at which the objective is undefined (not finite, or on the sentinel it maps an undefined point to) starts at the previous mode instead, and a solve that ends there is retried from it. Both are triggered by the objective, not by the size of the step, so neither touches a working prediction. A subject the adjoint declines, or one with no data, is predicted not to move.

On the FOCE/FOCEI benchmark fits the outer iterations fell by up to 60% at the same optimum (`mm` 166 → 67, `ctmm_pd_2state` 173 → 77, `pktte_joint` 110 → 46, `pk1` 51 → 31, `pk2_big` 98 → 71).

#### Which fits are predicted

The predictor serves models without `[mixture]` or `[covariate_nn]` whose outer gradient is the analytic one, under the NLopt optimizers and the built-in `bfgs`/`lbfgs` alike. Under IOV it leaves out a model in which a random effect moves a jump or a kink of the likelihood, such as a lag time: $dz/dx$ is the implicit function theorem’s, which needs $\nabla_z l$ to be continuous around the mode. A covariate network is left out because there it costs time and saves none: on the DCM with normalised inputs, from ten perturbed starts each way, it reached optima of the same quality (median OFV −1452 against −1483 without it, better on five of the ten starts), but the fits ran to the iteration cap with or without it, so the response through the network’s weights only added cost: 1.4× the wall time. Those fits are limited by the multimodal weight landscape, not by how closely the inner modes track the outer step, which is the error the predictor removes. On saturating units the path also decides which optimum a fit reaches, which is why a network’s inner solves are not seeded either. A warm inner solve is seeded with the Gauss–Newton metric, stacked over $[\eta, \kappa]$ under IOV and read off the recording of its own first gradient where that has one; a cold start stays unseeded, because the metric’s full first step [selects the basin](../model-file/fit-options.llms.md#escaping-a-multimodal-individual-objective). The predictor serves Laplace too. The quadrature is centred on the same conditional mode, so its mode response is FOCEI’s: the exact inner Hessian $\nabla^2_\eta l$, not the Gauss–Newton $\tilde H$ that places the nodes under the FOCEI anchor. It is formed from the quadrature’s own tape and equals FOCEI’s to rounding. On a hard Laplace fit it decides the result: on `pk2_big` (26 parameters, five random effects) it reaches OFV −3485.11, against −3458.81 without, in two-thirds of the work. On an easy one it changes no iteration count, since Laplace stops on the [objective-change criterion](../estimation/agq.llms.md#where-agq-stops) about 20 iterations in. Each warm inner solve there starts from the exact inner Hessian the previous gradient pass formed at its mode, and the objective’s exact anchor reuses that pass’s Hessian too, so the Hessian is formed once per subject and evaluation.

It does not serve AGQ with more than one node. Each response row is one more sweep of a tape that grows with the node grid, while the inner work the prediction saves does not: on `pk2_big` at three nodes per effect (243 nodes) it cost 1.5× the work under the exact anchor and 1.2× under the Gauss–Newton anchor, for 0.026 and 0.013 OFV, and on the `pk1` AGQ-3 fits 0.88–1.02× for none.

### Predicted line-search probes

The built-in BFGS and L-BFGS loops (`Optimizer::Bfgs` and `Optimizer::Lbfgs`, reachable from the Rust API only: the model-file keywords `bfgs` and `lbfgs` select NLopt L-BFGS, which this does not change) predict the starts of their line-search probes the same way, from the incumbent’s mode response ([\#3638](https://github.com/FeRx-NLME/ferx-core/issues/3638)). The accepted probe’s modes then start the gradient pass at that step, which adds only the gradient instead of solving the same point a second time. A model outside the predictor’s scope keeps the previous-mode probes, and `FERX_PROBE_PREDICT=0` restores them everywhere.

### The final inner loop

When the outer optimizer stops, ferx restores the best point it saw ([\#59](https://github.com/FeRx-NLME/ferx-core/issues/59)) and runs one more inner loop there — the EBEs that reach the sdtab, the covariance step and the reported objective come from that solve, not from the trajectory.

That solve runs **cold**, from η = 0. When it reproduces the best value the optimizer saw, in total and for every subject, to within **0.05 OFV units**, it is what the fit reports and no further solve runs. That is the ordinary case.

When it does **not** reproduce that value, two more candidates are scored on the same objective: the EBEs the optimizer was minimising against, exactly as it left them, and a re-solve seeded from those. Each subject then keeps its lowest (see [below](#final-ebes-per-subject)). Before [\#833](https://github.com/FeRx-NLME/ferx-core/issues/833) only the cold solve ran, so where it settled at a different η̂ than the trajectory had, the reported OFV came out *above* the best-seen value the point had just been restored for (+3.5 on a fluconazole 2-cpt binding model), and the covariance step ran at those different EBEs. The held EBEs are scored as a candidate in their own right, not merely used as a seed, because a re-solve is not guaranteed to improve on the point it starts from.

#### Each subject keeps its lowest objective

The population objective is a sum over subjects, so the choice is made per subject, with a subject’s η̂, `H` and κ̂ moving together ([\#2646](https://github.com/FeRx-NLME/ferx-core/issues/2646)). The best whole candidate is the start, and a subject leaves it only for another that scores more than 0.05 lower, so solver noise moves nobody. No single candidate need hold every subject’s best: on a 15,660-subject vancomycin model (macOS arm64) the cold solve scored 186184.57 and the optimizer’s EBEs 186184.23, and the per-subject choice reported 186183.74, below both. Under `laplace` and AGQ the objective has no per-subject term of this form, so the whole candidates compete and the lowest total is reported.

The 0.05 bound is absolute, like the [opposite direction’s](#cold-solve-better). It used to be relative, `1e-3·(1 + |OFV|)`, which is 4.3 units at OFV 4,310 and 186 at OFV 186,000, so a cold solve 2.3 units above the best-seen value was reported as it stood, with no warning. It is also tested per subject, because the totals can agree while one subject is lower under the cold solve and another under the optimizer’s EBEs. On the three benchmark models measured, every subject outside the named few agreed to better than `1e-3`, so the gap is a handful of subjects and not accumulated solver noise.

**The lowest objective is not always the deepest individual mode.** The inner loop minimises the individual objective, and the OFV adds the `log|H|` term on top, which favours a wide mode over a narrow one. In all seven subjects behind those gaps the cold solve had found the *lower* individual objective, and the EBEs the fit keeps scored lower on the OFV only through `log|H|`. So a reported η̂ can be a mode the Sobol screen would have moved a subject away from. Those subjects are the ones the warning names; read their `IPRED` and `IWRES` with that in mind.

#### The comparison as a diagnostic

A cold re-solve that lands materially worse — or returns no usable number at all — raises the `ebe_start_dependent` warning (see [Warnings](../warnings.llms.md#codes-start-dependence)), which quotes both objectives and names the subjects the cold solve missed on, largest gap first (the first ten, then a count). The estimates are unaffected; what depends on the starting point is the EBEs at them, and so every diagnostic built on those (IPRED, IWRES, CWRES, shrinkage) plus the covariance step. Two things produce it, and the warning names both rather than guessing: an individual objective with more than one mode at these estimates, and an `inner_maxiter` a cold start cannot converge within. Raising `inner_maxiter`, or `inner_restarts` for a suspected second mode, tells them apart.

The cold number is also what the convergence self-consistency check reads ([\#751](https://github.com/FeRx-NLME/ferx-core/issues/751)); a fit whose “optimum” exists only under a warm start is still rejected. That check keeps its relative `1e-3·(1 + |OFV|)` bound: it asks whether the fit converged, not which EBEs to report, so a fit can raise this warning and still be `converged: true`.

#### When the cold solve is *better*

The comparison runs in the other direction too ([\#1565](https://github.com/FeRx-NLME/ferx-core/issues/1565)). Every evaluation warm-starts from the incumbent’s EBEs (see [Warm Starting](#warm-starting)), so a subject that enters a secondary individual mode early — at poor initial estimates — can be carried there for the whole trajectory. The optimizer then minimises a surrogate that lies *above* the FOCE(I) objective, and its estimates are that surrogate’s optimum. The cold solve finds the lower mode, and the OFV it reports is correct *at* those estimates; the estimates themselves are not the optimum of it.

So when the cold solve lands more than **0.05 OFV units below** the objective the optimizer saw at the same point, the run is not converged, whichever way NLopt stopped. The bound is absolute rather than relative because one subject’s mode switch is worth the same number of units at OFV 790 as at 65,000. ferx then **restarts the optimizer from that point** on the remaining `maxiter` budget, through the same machinery as a [mid-descent stall](#stopping-without-converging). The restart’s first inner solve is cold, so it optimizes the objective the fit reports. It is adopted unless it ends higher; a tie goes to the restart, whose own verdict is then the honest one. A restarted leg can trap again as θ moves on, so the restart repeats — up to three more times, each adopted on the same rule, all on the one budget (#2093). An adopted restart leaves an `optimizer_health` note in `FitResult.warnings`. If the gap survives, because no budget was left or the restarts ran out, the fit reports `converged: false` with an `ebe_start_dependent` warning. That warning says how far below the cold solve landed and how many subjects moved. Refitting from the reported estimates is the remedy, since a new fit’s first inner solve is cold.

The check also runs **during** each leg (#2093), not only once NLopt stops: at the 32nd, 64th, 128th, … feasible evaluation, the same cold solve is scored at the best point so far, and a gap ends the leg for the restart. Before, a trapped leg ran until NLopt itself gave up. On a 10-subject subset of the Michaelis–Menten benchmark below (`tests/ebe_basin_shift.rs`) the probe stops the trapped first leg at its 33rd evaluation, where a cold solve scores 68.08, and the restart converges at 63.29. A leg the probe clears runs on unchanged, at the cost of one cold inner pass per probe. On `examples/warfarin_dcm.ferx` as it was before it declared `init` (Linux), the probe caught a trapped first leg at its 64th evaluation instead of the 96th, and the restart converged at −1173.56 either way (#2204).

A probe ends the leg only when the gap comes from at least **1 % of the subjects** (#2600). On a large population a handful of subjects almost always sits in a lower cold mode: a 5,937-subject FOCEI fit had every leg cut at its 32nd evaluation, by 3 to 19 subjects, and ended with \|g\|∞ = 16. A restart throws away the optimizer’s curvature memory, so below that share the leg keeps running instead, with the cold modes as its next warm starts. The end-of-leg check above still runs on every leg. On the 200-subject benchmark below, without the warm-start predictor, 5 subjects (2.5 %) switch at the 32nd evaluation, so the probe restarts. In a test that raises the share to 5 % so the same probe absorbs them, the fit reaches the same optimum in 76 evaluations instead of 102.

On the Michaelis–Menten ODE benchmark from the \#1564 kit (200 subjects, perturbed initial estimates), ferx used to report OFV 784.33 as converged, with the optimizer’s own objective at that point 872.70. Four subjects held a high-V_(max) / low-V / low-k_(a) mode. The restart reaches 775.39 with different estimates (TVVMAX 1.261 → 1.194, TVKM 4.24 → 3.90). NONMEM 7.6 FOCEI evaluates the two points at 784.349 and 775.414 when its own η search gets enough starts (`MCETA=200`), a gap of 8.935 against ferx’s 8.938. Without `MCETA`, NONMEM’s cold η search puts one subject in the higher mode at the optimum. Its own estimation from these starting values stops with rounding errors at 814.84.

#### A restart that does not leave its own start

A restart, for a basin shift or a [mid-descent stall](#stopping-without-converging), starts at the previous leg’s estimates. A basin-shift restart’s gain is mostly the EBE modes the cold solve found, not a step in θ, so it often ends closer to its own start than the escape step of 0.01 in the optimizer’s scaled space. The plateau rule and the verified-stop rule both require that step of a stop NLopt reported as a bare `Failure`, to tell a fit that descended from one that twitched and died at its start (#751). Before [\#2707](https://github.com/FeRx-NLME/ferx-core/issues/2707), that alone made such a restart `converged: false`, however sound its stop: flat tail, a cold solve that reproduces the best objective seen, no subject off its modes.

Now a restart rejected on that one ground is asked the question a [warm start at an optimum](../estimation/optimizers.llms.md#warm-start-at-an-optimum) is asked: the optimizer is restarted from a perturbation of the restart’s point, and if it comes back to within 0.01 OFV, the point is reported converged. On a multimodal inner problem that perturbed run can trap in a higher mode as the fit did, so it runs the same restart chain before its answer is read. Only the fit’s own restarts are announced in `FitResult.warnings`, not the perturbed run’s.

The check costs nothing on a restart that converged on its own terms, or that was rejected for any other reason. When the perturbed run instead ends more than 0.01 below the restart, the restart was not finished, and the perturbed run’s result is reported, with its own `converged` verdict. That is not done on the first attempt, whose stall at the user’s initial estimates stays flagged; a restart’s start is not the user’s. When it reaches no verdict, the restart is reported `converged: false` as before. The perturbed run spends what is left of the fit’s `maxiter` budget; when it runs out, the fit reports the budget spent (`eval_budget_spent`) and the advice to increase `maxiter`. Either way the restart’s notice in `FitResult.warnings` says which run the reported estimates come from.

On a simulated population of 80 subjects, 24 of them flip-flop (`tests/fixtures/flip_flop_pop/`, fitted in closed form and as an ODE), both fits end at the optimum, OFV −3392.235417, and are now reported converged. The closed form stops through the verified-stop rule and the ODE twin through the plateau rule. The check costs about 85–95 more objective evaluations (73 → 156 and 112 → 208), about twice each fit’s run time (Linux).

## Configuration Example

    [fit_options]
      method     = focei
      maxiter    = 500
      covariance = true
      # optimizer omitted → uses the default (auto); set explicitly to switch
