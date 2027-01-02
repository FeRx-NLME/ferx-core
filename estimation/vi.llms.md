# Variational Inference

> **Maturity: experimental** — see [Feature Maturity](../maturity.llms.md) for what this means.

## What it is

Variational inference (VI) is a third way to **marginalize the random effects**, alongside the two ferx already offers:

| Approach | How `η` is handled | Methods |
|----|----|----|
| Profile it out at its mode | inner optimization per subject per iteration | `foce`, `focei`, `laplace` |
| Sample it | MCMC / importance sampling | `saem`, `imp`, `impmap`, `bayes` |
| **Approximate its posterior** | fit `q(η)` and optimize its parameters | **`vi`** |

VI posits a tractable posterior `q_φᵢ(η)` for each subject and optimizes every `φᵢ` *jointly* with the population parameters, by maximizing the evidence lower bound (ELBO). There is no inner loop: `φ` persists across iterations the way an EBE warm-start does, but it is optimized rather than re-solved.

The method follows Janssen et al. (2024), who introduced mixed-effects estimation to deep compartment models and found VI more stable than FOCE when the fixed-effects part is a neural network. Nothing about the implementation is specific to that case — `method = vi` works on any supported model.

## When to reach for it

- **Deep compartment models** (`[covariate_nn]`). This is the case the method was built for: a highly flexible fixed-effects model makes the FOCE inner loop’s landscape shift under it every iteration, and Janssen et al. report FOCE behaving erratically as a result.
- **When you want per-subject posterior uncertainty.** VI produces each subject’s posterior *covariance* as a by-product, where FOCE and Laplace need a Hessian for it.
- **High inter-individual variability**, where the FO approximation is known to be poor and a mode-centred Gaussian is a stretch.

Reach for something else when you need a defensible likelihood for model comparison as the primary output — see [The ELBO is not an OFV](#the-elbo-is-not-an-ofv) — or when your model has non-Gaussian endpoints, which VI does not support. IOV **is** supported; see [Inter-occasion variability](#inter-occasion-variability).

## The objective

For each subject, VI maximizes

$$\text{ELBO}_i = \mathbb{E}_{\eta \sim q_i}\!\left[\log p(y_i \mid \eta, \theta, \Sigma)\right] - \mathrm{KL}\!\left(q_i \,\|\, N(0, \Omega)\right) \;\le\; \log p(y_i)$$

Because both the prior and `q` are Gaussian, the KL term is available in closed form, so **only the data term needs Monte Carlo**. That is a large variance reduction over estimating the whole bound by sampling, and it has a second consequence: with the KL analytic, the ELBO-maximizing `Ω` is exactly

$$\Omega^* = \frac{1}{N}\sum_i \left(S_i + \mu_i\mu_i^\top\right)$$

so `Ω` leaves the stochastic optimization entirely. Janssen et al. step `Ω` by gradient descent and report it fluctuating badly during training (their Fig. 3); taking the exact maximizer removes that failure mode by construction rather than by tuning. Set `vi_omega_update = adam` to reproduce the published behaviour.

## The ELBO is not an OFV

This is the one thing to internalize before using the method.

The ELBO is a **lower bound** on the log marginal likelihood. `−2 × ELBO` is therefore an *upper* bound on `−2 log L`, and:

- it is **not** comparable with a FOCE, FOCEI, SAEM or Laplace OFV;
- it is **not** comparable across variational families — a richer family raises the bound without the model fitting any better;
- it is **not** a `−2 log L`, so it does not belong in an AIC or a likelihood-ratio test.

Accordingly, `ofv` is `NaN` after a VI fit by default, with a warning saying why. No number at all is safer than a number that looks like an OFV and is not one. The bound itself is reported on `FitResult$vi$neg_two_elbo`, where it is useful for judging convergence and for comparing VI fits of the same data with the same family.

To get a genuine marginal likelihood at the VI estimate:

    [fit_options]
      method       = vi
      vi_final_ofv = laplace     # EBE reconvergence + the FOCE objective; cheap, deterministic

for a **deterministic** quadrature `−2 log L`:

    [fit_options]
      method        = vi, laplace
      n_agq         = 21
      agq_eval_only = true

or, for an importance-sampling `−2 log L` with the full IS diagnostics:

    [fit_options]
      methods        = vi, imp
      imp_eval_only  = true

Any of the three is a reasonable way to finish a VI fit for a model you intend to report. The middle one is the tightest: adaptive quadrature converges to the exact marginal as `n_agq` rises and carries no Monte-Carlo error, so two runs agree bit for bit and the number is comparable across fits without a sampling caveat. It costs `n_agq ^ n_eta` likelihood evaluations per subject, so it suits `n_eta ≤ 4`. The IS route scales better in `n_eta` and brings its own diagnostics.

Evaluating the marginal this way also lets you read the **bound gap** directly: `−2·ELBO` minus the AGQ `ofv` is `2·KL(q ‖ p(η|y))` summed over subjects, which is the quantity [`elbo_tightness_ratio`](#is-the-bound-tight-elbo_tightness_ratio) approximates. That inequality is enforced as a test — see the note below.

### The bound is verified, not assumed

`−2·ELBO ≥ −2 log p(y)` is a theorem, but an implementation can still violate it. It is checked per subject against adaptive Gauss–Hermite quadrature — which reproduces NONMEM `LAPLACIAN` to six significant figures, and is itself pinned to a closed-form marginal at machine precision on a linear-Gaussian fixture — over a sweep of deliberately-wrong `q`s, in one and two `η` dimensions, for both the ELBO formula and the number `FitResult$vi$neg_two_elbo` reports. See `src/estimation/vi/elbo_agq_bound.rs`.

Worth knowing what that does *not* cover, since the bound is one-sided: an objective that came out too *large* would satisfy it more comfortably, so it is paired with a two-sided check of the Monte-Carlo ELBO against a deterministic quadrature ELBO, and an exact comparison of the closed-form KL.

## Options

All keys go in `[fit_options]`.

| Key | Default | Meaning |
|----|----|----|
| `vi_iters` | 25000 | **Ceiling** on Adam iterations; the fit stops earlier once it has settled — see below |
| `vi_mc_samples` | 32 | Monte-Carlo draws per subject per iteration. Sets the noise floor the settling test measures against, so it decides where the fit stops — see below |
| `vi_lr` | 0.02 | Adam learning rate |
| `vi_grad_clip` | 1e4 | Global-L2 gradient clip on the Adam steps; `0` disables it. Keeps one catastrophic gradient from freezing the optimizer — see below |
| `vi_family` | `full_rank` | `full_rank` or `mean_field` |
| `vi_omega_update` | `closed_form` | `closed_form` or `adam` |
| `vi_sigma_update` | `closed_form` | `closed_form` or `adam` |
| `vi_avg_last` | final 25% | Polyak averaging window (iterations) |
| `vi_eta_grad` | `auto` | `auto`, `analytic`, or `fd` |
| `vi_kl` | `analytic` | `analytic` or `mc` — how the KL half is evaluated |
| `vi_final_ofv` | `none` | `none` or `laplace` |
| `vi_seed` | fixed default | Seed for the common random numbers |

### Choosing a family

`full_rank` fits `q(η) = N(μ, LLᵀ)` with a full covariance and is the default. `mean_field` fits a diagonal covariance: `O(d)` parameters per subject rather than `O(d²)`, so it is preferable once `n_eta` is large — at the cost of a looser bound whenever the true posterior is correlated, which for CL/V it almost always is.

How much looser is not a matter of taste: for a Gaussian posterior with precision `H = Σ⁻¹`, the best diagonal `q` matches the diagonal of the **precision** (`Sₖₖ = 1/Hₖₖ`, which is smaller than `Σₖₖ`), and the bound it pays is

$$-2\cdot\mathrm{ELBO}_{\text{mean field}} - (-2 \log p(y)) = -\log(1 - r^2)$$

with `r` the posterior *precision* correlation, for two random effects; in general the cost is `log(det Σ · Πₖ Hₖₖ)`, which is zero exactly when the posterior is uncorrelated. On warfarin with `block_omega (ETA_CL, ETA_V)` the two families converge to the same parameter vector (max drift 0.89%) and `mean_field`’s bound is **7.70 units** looser. So `mean_field` is a scaling decision, and on a strongly correlated posterior it costs real tightness — check `elbo_tightness_ratio` after switching.

### The KL half: `vi_kl`

By default the `KL(q ‖ N(0, Ω))` term is taken in closed form, so only the data term is sampled. `vi_kl = mc` estimates it from the same draws instead, as `E_q[log q(η) − log p(η | Ω)]`.

Both estimate the same objective and `mc` is unbiased, so this is a **variance** choice, not an accuracy one. Three reasons it exists:

- It reproduces Janssen et al., who sample the whole ELBO.
- It is what a variational family with no closed-form KL — a mixture, a normalizing flow — will need. Such a family falls back to it automatically, with a warning, rather than failing; `FitResult$vi$kl` reports which route actually ran and `n_kl_fallback_subjects` how many subjects fell back.
- It cross-checks the analytic KL against a route sharing none of its algebra, the same way `vi_eta_grad = fd` cross-checks the analytic `∂/∂η`.

Expect a noisier ELBO trace; raise `vi_mc_samples` to compensate. Keep `vi_omega_update = closed_form`, which stays valid under a sampled KL because the sampled `∂KL/∂Ω` has the closed form as its expectation.

Combining `vi_kl = mc` with `vi_omega_update = adam` is the one configuration in which nothing exact anchors `Ω` — the closed-form maximizer is off and the gradient replacing it is sampled — and it warns (`W_VI_OMEGA_UNANCHORED`). Either option alone is fine: under the analytic KL the `Ω` gradient is exact, and under the closed form `Ω` never enters the stochastic optimization at all. It is a warning rather than an error because that pair is precisely what Janssen et al. run, so reproducing their result is a legitimate reason to ask for it — expect the `Ω` fluctuation their Fig. 3 shows.

The gradient uses the path-derivative (“sticking the landing”, Roeder et al. 2017) estimator, which drops a score term with zero expectation. That lowers variance — decisively so near the optimum, where it is the only remaining noise — and makes the KL gradient vanish exactly when `q` equals the prior. One consequence worth knowing if you are reading the code: under `vi_kl = mc` the reported `φ` gradient is deliberately not the derivative of the reported ELBO.

### Why there is no convergence tolerance

The objective is a Monte-Carlo estimate, so a per-iteration improvement test would stop on noise rather than on convergence. VI instead treats `vi_iters` as a **ceiling** and stops once the remaining drift is indistinguishable from that noise, judged on a moving summary of the trace together with the stability of the parameters themselves. `n_iterations` reports what actually ran and `converged` whether it had in fact settled.

That summary is deliberately **robust**: the two windows are compared by their medians, and the tolerance is sized from the median absolute deviation rather than the sample variance. A mean/variance version is fooled by exactly the traces that most need catching — an unhealthy run is heavy-tailed, and a few outliers inflate the spread until the tolerance swallows whatever systematic drift is left, so the run certifies itself at the earliest iteration arithmetically allowed (#1119). Median and MAD are unmoved by that tail.

Whether a healthy fit notices depends on which of the two criteria stopped it. A run that stopped on **parameter stability** is untouched — `propofol_schnider` and `vancomycin_uvm` still stop at 2500 and 2000 iterations and reproduce every estimate and `−2·ELBO` digit for digit. A run that stopped on the **trace** is slightly more conservative, because the MAD of a mildly leptokurtic trace sits a little below its standard deviation: the tolerance tightens and the run stops later at the same answer (`warfarin` 5125 → 8375 iterations, `two_cpt_oral_cov` 6625 → 7250, `warfarin_iov` 3500 → 3625, with every `θ`, `Ω` and `σ` agreeing to four or five significant figures).

Settling is not the same as landing somewhere good — a stuck optimizer also stops moving. Read [`elbo_tightness_ratio`](#is-the-bound-tight-elbo_tightness_ratio) alongside `converged`.

Either criterion is sufficient, so the second one is stated carefully. It measures **both** halves of the optimization — the packed population vector *and* `φ`, the per-subject variational parameters — because `φ` is what a VI fit is usually for, and a model whose `θ`/`Ω`/`σ` settle first would otherwise stop while the posteriors were still moving. Both must be still, on the same window and tolerance.

The population half is still disabled outright when every population parameter is FIXed and you are fitting `q` alone — a reasonable thing to ask for, since it is how you read per-subject posteriors at a known estimate. There the test would compare a constant against itself, so convergence rests on the objective alone and a warning says so.

### How `σ` is updated

`Ω` is not the only population parameter with an exact ELBO maximizer. For a single proportional or additive residual error, stationarity of the data term gives

$$\sigma^{*2} = \frac{1}{n_{obs}} \sum_{obs} \mathbb{E}_q\!\left[\frac{(y - f(\eta))^2}{f(\eta)^2}\right]$$

(the `f^2` divisor present for proportional error, absent for additive). `vi_sigma_update = closed_form`, the default, takes that maximizer each iteration, so `σ` never enters the stochastic optimization. It costs nothing: the same identity expresses the sum in terms of the `σ` gradient the ELBO already computes, so no extra pass over the data is needed.

**Why this is the default.** Exactness and consistency with `Ω`, rather than a measured improvement: it makes `σ` the exact conditional maximizer, so that coordinate carries no `vi_lr` sensitivity of its own. At adequate draw counts the two routes agree to ~0.3 OFV on warfarin, with `adam` marginally ahead, so do not expect `closed_form` to change a converged answer. Error structures with no scalar stationary point — combined error, several `σ`, per-endpoint or covariate-selected error, correlated residuals, M3 BLOQ, IIV-on-RUV, FREM, or a FIXed `σ` — fall back to `adam`, with the reason in `FitResult$warnings`.

#### Why the default is 32 draws

**The thing actually worth knowing about `σ`.** At `vi_mc_samples = 8` — the default before this was measured — a warfarin fit (`data/warfarin.csv`) returns `σ ≈ 0.0138` where AGQ (`n_agq = 9`) and FOCEI both give `0.010565` — **31% high**, with the OFV 9.4–9.6 units short of AGQ’s `−285.977`. Since per-subject posterior width scales with `σ²`, an error that size makes every reported variational covariance about 1.7× too wide. This is **not** a defect in the `σ` update: `closed_form` gives `0.013810` and `adam` `0.013932` on the same data, and both stop showing it at higher draw counts.

**The gap by draw count.** Measured against AGQ’s `−285.977`, the OFV gap runs **9.6 units at 8 draws, 1.4 at 32, and 0.37 at 128** (`−285.606`), with `σ` +31%, +10% and +5% respectively. The draw count sets the noise floor the settling test measures against, so too few draws do not merely make the fit noisy — they change where it stops.

> **WARNING:**
>
> The convergence rule has a drift check that demotes a run stopping at its noise floor while the objective is still falling (see [Why there is no convergence tolerance](#why-there-is-no-convergence-tolerance)). It does not catch every case here, because there are two different failures at 8 draws and it only sees the first:
>
> - **Still descending at the ceiling.** With the default `vi_seed`, the run reaches `vi_iters = 25000` still moving and reports `converged: false` — correctly.
> - **Settled at a biased fixed point.** With `vi_seed = 99` and *otherwise default options*, the same fit stops at 17 125 iterations and reports **`converged: true`** at `σ = 0.013761` (+30%) and an OFV of `−276.569`, 9.4 units short. The ELBO trace tail really has plateaued — a sign test over it finds 4 of 9 block steps falling, i.e. noise — so nothing flags it. Raising `vi_iters` to 150 000 produces the same outcome from the default seed (converges at 30 500, `σ = 0.013690`).
>
> `elbo_tightness_ratio` does not catch it either — it read `0.989` on that run, a healthy value, because it measures whether `q` matches the posterior *at the current parameters*, and it does.
>
> **This is why the default is 32.** Across the seeds tried at 32 draws, none certified a materially wrong fit: the runs that reported `converged: true` landed `σ` +10% with the OFV within 1.4 units, and a seed that fell into a bad basin (`σ = 0.079`, OFV `−34`) was correctly reported `converged: false`. The failure above is a property of the noise floor, not of a particular seed, so on a residual error under ~3% it is still worth checking `σ` against a `method = laplace` or `focei` fit rather than reading `converged` alone.

#### If a VI fit lands short

Three consequences worth carrying:

- **If a VI fit lands well short of a FOCEI or AGQ fit of the same data, raise `vi_mc_samples` first.** More iterations do not fix the estimate — 150 000 at 8 draws still lands 9.1 units short — and, worse, they let the run settle and certify itself. This is the right knob for the failure *described here*: a fit whose `q` is in the correct basin and whose bound is tight (`elbo_tightness_ratio` near 1), limited only by Monte-Carlo noise. It is the wrong knob for a fit reporting a tightness ratio in the hundreds or thousands — there `q` is nowhere near the posterior, more draws do not help, and the thing to check is [gradient clipping](#grad-clip).
- Lowering `vi_lr` also works (`0.002` reaches −285.9 at 8 draws), but it is tuning where the draw count is the principled knob.
- **Chaining `[focei, vi]` does not help.** Starting from the fitted FOCEI point, the fit still ends at `σ ≈ 0.0141`: `σ` legitimately rises early, because FOCEI’s value is not the ELBO’s conditional optimum given a `q` that starts at the prior, and the run stops before it comes back down. So a bad `σ` here is not a bad-basin problem and a warm start is not the remedy.

### Why the estimate is averaged

The last iterate of a stochastic optimizer is a draw carrying the full gradient noise of its final step. Reporting it unaveraged would make two runs of the same fit disagree by more than the estimator’s actual accuracy. The reported estimate is therefore the mean over the final `vi_avg_last` iterations (Polyak–Ruppert averaging), matching what Janssen et al. do.

### Reproducibility

Random draws come from a seed derived deterministically from `(vi_seed, iteration, subject, sample)` rather than from a shared RNG, so a fit is reproducible regardless of thread count. `q` starts at the prior and `θ` at the model file’s initial estimates — no random initialization.

### Parameter bounds

Declared bounds are respected. `theta TVCL(0.13, 0.001, 10.0)` constrains a VI fit exactly as it constrains a FOCE/FOCEI or SAEM fit: Adam is unconstrained, so each step is followed by a projection back into the box, and `Ω`/`σ` pick up the same runaway guards the other estimators get. A `θ` that ends up pinned against a bound raises the usual boundary warning.

Bounds are enforced in the same transformed space the optimizer works in (log for a sign-constrained `θ`), so a reported estimate sitting *on* a bound can differ from the declared value in the last significant digit — the same behaviour as every other method.

### Ω structure

A `block_omega` declaration is honoured. In a mixed `Ω` —

``` ferx
block_omega (ETA_CL, ETA_V) = [0.09, 0.02, 0.04]
omega ETA_KA ~ 0.30
```

— the `ETA_KA`/`ETA_CL` and `ETA_KA`/`ETA_V` covariances are not parameters, and VI leaves them at exactly zero rather than letting them pick up sampling correlation. Both `vi_omega_update` routes preserve this: the closed-form maximizer masks `Ω` directly, and the Adam route simply gets no gradient at those coordinates. Cross-checked externally — nlmixr2 7.0’s `est = "emvi"` holds the same two slots at exactly zero on the same declaration, under both variational families, while estimating the declared block. A `FIX`ed random effect likewise keeps its whole declared row and column of `Ω`, not just its own variance.

## Gradient clipping, and the freeze it prevents

`vi_grad_clip` bounds the length of the gradient vector before each Adam step. If `‖g‖₂` exceeds it, the whole vector is rescaled to that length; the direction is untouched. It defaults to `1e4` and `0` turns it off.

This looks like a nuisance parameter and is not. Without it, VI on warfarin from the initial estimates in `ferx-testdata/warfarin_pk` — `TVCL 0.3, TVV 2, TVKA 1.0, σ 0.01`, an ordinary distance from the optimum, and the same values NONMEM’s control stream uses — did not converge slowly. It froze.

### The mechanism

Adam does not use the raw gradient. It keeps a running mean `m` and a running mean of *squares* `v`, and steps by `lr · m̂ / √v̂`. The two have very different memories: `beta1 = 0.9` forgets in ~10 iterations, `beta2 = 0.999` in ~1000.

At `TVV = 2` the model predicts almost nothing at late times, and a proportional error model turns that into `(y−f)²/(σf)²`. Iteration 0 evaluates at `−2·ELBO = 1.5e14`. That gradient enters `v`, leaving `v ≈ 1e25` and `√v̂ ≈ 1e12`. Once the fit recovers and ordinary gradients are ~`1e3`, the step is `lr·1e3/1e12 ≈ 1e-9·lr` — zero for practical purposes — and `v` sheds those twelve orders of magnitude only at `0.999` per iteration, which takes tens of thousands of them.

So the optimizer stops moving. And because a frozen trace is a flat trace, the settling rule then fires at the earliest iteration it is allowed to, and the fit reports itself converged.

> **IMPORTANT:**
>
> Warfarin, `ferx-testdata` initial estimates, against the NONMEM FOCEI run in that folder (`nm/run1_focei.lst`) started from the same values:
>
> |  | TVCL | TVV | TVKA | σ | objective |
> |----|----|----|----|----|----|
> | VI, `vi_grad_clip = 0` | 0.2431 | 2.4750 | 0.7939 | **148.41** | `−2·ELBO` 3.6e7 |
> | VI, `vi_grad_clip = 1e4` | 0.132693 | 7.73787 | 0.81100 | 0.01162 | `−2·ELBO` −284.61 |
> | NONMEM FOCEI | 0.132695 | 7.73770 | 0.810795 | 0.010565 | OFV −286.004 |
>
> `σ = 148.413159` is exactly `exp(5)`, ferx’s internal runaway guard — the fit ran to an implementation ceiling. It stopped after 1500 iterations of a 25 000 ceiling. NONMEM converges from these values in under a second.

Two things this was *not*, both worth stating because both were checked:

- **Not a bad basin.** Profiling `−2·ELBO` against `TVV` with everything else held fixed is monotone from 2 to 20. There is no local minimum near 2.47; the optimizer was walking away from a downhill direction.
- **Not `σ`.** The closed-form `σ` update is the exact conditional maximizer given `q`, and it was behaving correctly — a `q` that predicts near-zero concentrations really does imply an enormous proportional `σ`. Pinning `σ` at the FOCEI value still left `TVV` at 2.83 after 25 000 iterations. `σ` at its bound was the symptom.

### Why the threshold barely matters

Adam is scale-invariant in steady state: multiplying every gradient by a constant leaves `m̂/√v̂` unchanged. A clip that binds uniformly therefore does not move the trajectory, and clipping only bites during the transient, where it compresses the *ratio* between a catastrophic gradient and an ordinary one. On warfarin every setting from `1` to `1e5` recovers the reference and only `0` fails. Models that already converged are unchanged — `propofol_schnider` and `vancomycin_uvm` agree to seven significant figures with the clip on, and settle in the same number of iterations (2500 and 2000 respectively).

There is correspondingly little reason to tune this. Lower it only if a trace oscillates violently; raising it has no observed benefit.

> **NOTE:**
>
> Clipping each coordinate independently (`clamp(-c, c)`) shortens the largest components relative to the rest, which points the step somewhere the gradient does not. Clipping the norm is a uniform rescale and preserves direction exactly.
>
> The obvious refinement — set the threshold from a percentile of the gradient’s own recent history, as in AutoClip — does not work here, and measurably makes things worse (it left `−2·ELBO` at 2.4e9 on this fit). The early history *is* the pathology: when the first ten gradients are all ~`1e14`, a self-referential threshold sits at `1e14` and nothing is ever clipped. Breaking the freeze requires an external scale, even a crude one.

## Standard errors

Variational posteriors can **understate** posterior variance relative to MCMC, which Janssen et al. flag as a limitation of the approach. So `FitResult$vi$eta_covs` is for individual-level reporting and shrinkage, and is **not** the route to population standard errors.

How large the effect is depends on the model, and on warfarin it is **negligible**. Measured against NUTS at a fixed population estimate (4 chains × 20 000 draws, 0 divergences), the variational per-subject variance comes out at **1.00× the exact posterior’s** — 0.2% — with means agreeing to `2×10⁻⁵`. Thinning to two observations a subject moves it to **4%**. The reason it is this small is measurable rather than lucky: the Laplace covariance matches NUTS to 0.1% on the same fits, so the true per-subject posterior *is* Gaussian here, and a Gaussian `q` has nothing to get wrong. Both limits of this model are Gaussian — data-rich by asymptotics, data-poor because the `N(0, Ω)` prior dominates.

The **correlations** hold up as well as the variances, which matters because they are what `full_rank` exists for: against the same NUTS reference the variational correlations land within **0.008** — and they are not small correlations being reproduced, `(V, KA)` sits at `+0.67`. So `eta_covs` is validated as a covariance, not as a set of variances.

Both numbers above are from a dataset with a ~1% residual error. At a realistic **10%** residual the same comparison gives a variational variance of **0.96–0.98×** the exact posterior’s — a 3–4% understatement — and the decomposition attributes it: the *Laplace* covariance understates by the same 3–4%, and VI reproduces Laplace to 0.4%. So what is being measured there is the Gaussian family meeting a mildly non-Gaussian posterior, which is the effect the literature describes, rather than anything about the optimizer.

The **20–25%** figure in the literature comes from deep compartment models, where a neural-network structural model gives the per-subject posterior a geometry a 1-cpt model cannot produce. Treat it as the number for that regime, not a general one, and expect something closer to the measurements above on ordinary compartmental models. It has not been reproduced here, and if a deep compartment model returns an `Ω` that is *several times* too small, understatement is not the explanation either way; see [Reading `Ω` from a deep compartment model](#dcm-omega).

Those come from the ordinary covariance step — the same Hessian every other method uses (the exact R matrix in scope, the FD-of-OFV stencil outside it) — run at the VI estimate on the EBEs and `H` from VI’s final inner-loop pass. It is therefore a *Laplace* covariance at the VI point, directly comparable with the one a FOCE/FOCEI or SAEM fit reports, and `covariance_status` / `se_theta` behave exactly as they do elsewhere. It runs independently of `vi_final_ofv`: the covariance is the curvature of the Laplace objective, not of the ELBO, so a fit can legitimately report standard errors while leaving `ofv` as `NaN`. Set `run_covariance_step = false` to skip it; in a chain such as `method = [vi, focei]` it runs once, on the final stage.

## Reading the per-subject posterior

VI produces each subject’s posterior mean *and covariance* as a by-product, where FOCE and Laplace need a Hessian for the latter. Both are on `FitResult$vi$eta_means` / `$eta_covs`, and a `method = vi` fit also writes them to the fit YAML:

``` yaml
vi:
  eta_names: [ETA_CL, ETA_V, ETA_KA]
  eta_posterior:
    - id: "1"
      mean: [0.029863, 0.064874, 0.369859]
      cov:
        - [0.00002566, 0.00001221, 0.00001864]
        - [0.00001221, 0.00004973, 0.00008409]
        - [0.00001864, 0.00008409, 0.00036332]
```

Rows are keyed by **subject ID**, not position, so a posterior can be matched back to the data without relying on ordering. The ID is emitted as a quoted YAML string, so a zero-padded `001` reads back as the string it was in the data rather than as the integer `1`, and an ID containing `:` or `#` cannot reshape the document. The covariance is emitted in full rather than as a diagonal: the off-diagonals are the whole point of `vi_family = full_rank`, and a CL/V posterior correlation is usually the largest of them. Under IOV each entry also carries a `kappa_means` list, one row per occasion; a non-IOV fit omits the key entirely.

Two cautions carry over from [Standard errors](#standard-errors). This is the **variational** covariance, so it understates the true posterior variance — it is for individual-level reporting and shrinkage, not a route to population standard errors. And it is a converged-`φ` quantity: read it alongside `converged` and `elbo_tightness_ratio`, because a stuck optimizer also reports a covariance.

**In a chain, check `superseded_by`.** Everything under `vi` — the posteriors, both ELBO halves and `elbo_tightness_ratio` — is evaluated at the parameters *VI* ended on. A trailing evaluator (`method = [vi, laplace]` with `agq_eval_only`, or `method = [vi, imp]` with `imp_eval_only`) reads the fit out without moving it, so the block still describes the reported estimate and `superseded_by` is absent. A later **estimating** stage does move it: on `method = [vi, focei]` the reported `θ`/`Ω`/`σ` and subject diagnostics come from FOCEI while the `vi` block still describes the pre-FOCEI point. The block is kept — it is the only per-subject covariance in the result — but it carries `superseded_by: "FOCEI"` and a warning saying so. Read it at VI’s parameters, not the fit’s.

## Is the bound tight? (`elbo_tightness_ratio`)

`converged` answers “did the objective stop moving”, which a stuck optimizer satisfies just as well as a successful one. Read `FitResult$vi$elbo_tightness_ratio` alongside it.

The data term is `E_q[−log p(y|η)]`. Evaluated at the variational means it is `−log p(y|μ)`, and the gap between them is `≈ ½ tr(H·S)` — which is `d/2` per subject when `q` has the posterior’s curvature. The ratio is the measured gap over that expectation, so **≈ 1 is ideal** and single digits are unremarkable on a nonlinear model. Above 25 the fit emits a warning naming the likely cause.

This is what distinguishes a converged fit from a stuck one without running a second estimator. On a deep compartment model started badly it read **306.6** while the fit reported `converged: true` at 973 OFV worse than the same model started sensibly; started sensibly it read **0.54**.

If it fires: start from better values (`init` on a `[covariate_nn]` block, see [`[covariate_nn]`](../model-file/covariate-nn.llms.md#start-the-network-at-plausible-values-init)), or chain `method = [focei, vi]` to begin VI from a fitted point.

## Reading `Ω` from a deep compartment model

A `[covariate_nn]` typical-value function can be flexible enough to explain *between-subject* variation as a covariate effect. When it does, that variation leaves `Ω` — and **every health check on this page still reads green.**

Measured on a simulated busulfan-shaped DCM (60 subjects, `WT` and `CRCL`, IOV on CL, true `ω²(CL) = 0.09`), varying only the hidden layers and holding data, seed and options fixed:

| `layers` | NN weights | ω²(CL)    | −2 log L | AIC    |
|----------|------------|-----------|----------|--------|
| `[2]`    | 12         | 0.132     | 1151.3   | 1181.3 |
| `[3]`    | 17         | 0.132     | 1147.6   | 1187.6 |
| `[6, 6]` | 74         | **0.017** | 1061.0   | 1215.0 |

The `[6, 6]` fit reported `converged: true`, `elbo_tightness_ratio: 0.544`, `n_fd_subjects: 0`, and an OFV 87 points *better* than FOCEI’s on the same model. Nothing above would have told you it had lost 80% of the IIV.

**This is not the variational-variance effect** described under [Standard errors](#standard-errors). That one is mild (~20–25%), applies to `S_i`, and averages away over subjects. This is a property of the *fixed-effects* model, is not specific to VI, and grows with network capacity instead of washing out.

### What actually drives it

Not capacity on its own — **capacity relative to the number of distinct covariate patterns, in a space where those patterns are separable.** The dataset above has 60 subjects and 60 distinct `(WT, CRCL)` pairs, so a 74-weight network can index subjects. Three fixtures in `tests/vi_dcm_omega_recovery.rs` separate the ingredients:

| Covariate design | `[4]` → `[8, 8]` (22 → 114 weights) |
|----|----|
| 12 tied levels, 5 subjects each | 0.089 → 0.085 — no collapse at any width |
| 60 distinct values on **one** covariate | 0.126 → 0.107 — no collapse |
| 60 distinct **`(WT, CRCL)`** pairs | 0.072 → **0.005** — 17× collapse |

Ties defeat it outright: five subjects sharing a covariate pattern cannot be told apart by any typical-value function, however flexible. A single subject-unique covariate is also not enough — 60 distinct values on one axis still ask a `tanh` network for a wiggly interpolant over an ordered domain, which its smoothness bias makes hard to reach. Two scattered covariates make the subjects trivially separable, and that is when `Ω` goes.

### How to tell it happened

- **Watch `σ`.** Across every fit above it stayed at 0.089–0.092. Variance the network *takes* from `Ω` does not reappear in the residual, so a plausible `σ` alongside a shrunken `Ω` is the signature — not reassurance.
- **Use AIC, on `vi_final_ofv = laplace`’s `ofv`, never the ELBO.** The collapsed fit buys 87 points of −2 log L with 57 extra parameters, so AIC rejects it by 27 without being told anything about `Ω`. It is a blunt guard — it penalises capacity unconditionally — but it points the right way.
- **Refit the same structure with FOCEI, SAEM, or a parametric covariate model.** On the busulfan data, FOCEI (0.120), a `[focei, vi]` chain (0.101) and VI at `layers = [3]` (0.132) all agree near the truth; only cold-started VI at `[6, 6]` disagrees. FOCEI is not more trustworthy here in principle — its outer loop simply never reached the memorising optimum that VI’s Adam found.

Regularizing the network is the direct fix: `nn_l2` (weight decay) and `nn_smooth` (curvature) apply under `vi`, on the same scale as under FOCEI — see [Covariate-NN regularization](../model-file/fit-options.llms.md#covariate-nn-regularization-nn_l2-nn_smooth). A positive `nn_l2` shrinks the spurious covariate-driven variation the collapse is made of, and, as a side effect of pinning the network’s weight symmetry, lets the fit settle and early-stop rather than running the full `vi_iters` ceiling. Convergence is judged on the **penalized** objective the optimizer descends — reported as `vi.objective_trace`, which is populated only when regularization is active (empty means “identical to `vi.elbo_trace`”) — while `vi.elbo_trace` stays the clean bound. It is not a substitute for sizing the network to the design and checking `Ω` against a second estimator — do both regardless.

## Inter-occasion variability

IOV (`kappa`) is supported. The variational posterior covers the **stacked** vector `[η, κ₁ … κ_K]` for each subject, against the block-diagonal prior `Σ_b = Ω_bsv ⊕ Ω_iov^⊗K`. Because `K` is a per-subject quantity, subjects with different occasion counts carry differently-sized `q`; nothing else about the method changes, and `Ω_iov` gets the same exact-maximizer treatment as `Ω`, pooled over all occasions of all subjects.

`FitResult$vi` reports per-occasion `κ` means alongside the `η` means.

One caveat worth knowing before you read `Ω_iov` closely. Variational posteriors understate posterior variance, and `Ω_iov` is estimated as a mean of `S + μμᵀ` over occasions — so the understatement biases it **downward**, and unlike `Ω_bsv` (averaged over subjects) it has comparatively few occasions to average that bias away. On a simulated 60-subject, 4-occasion recovery fit, `Ω_iov` came back about 24% low while `θ` landed within 2%. Treat `Ω_iov` from a VI fit as an estimate with a known downward lean; if it is the parameter you care about, confirm it with SAEM or FOCEI.

The lean is not the whole story, and the design can dominate it. On a busulfan-shaped fit pairing a `TIME` decline with per-occasion `κ` (true `Ω_iov = 0.09`), `Ω_iov` read **high** — 0.16 under VI, and 0.16–0.18 under FOCEI and a `[focei, vi]` chain alike. When `κ` and a systematic trend compete for the same signal (see [below](#time-varying-clearance-and-iov-together)), that confounding moves `Ω_iov` further than the variational bias does, and it moves it in every estimator. Read the two together rather than assuming a direction.

### Time-varying clearance and IOV together

A clearance that declines over a course (the busulfan shape) and a per-occasion `κ` are *confusable by construction* — both make clearance differ between early and late records, and only the shape of the difference distinguishes them. Both are supported together, whether the time dependence comes from the `TIME` built-in or from a time-varying covariate.

Two practical points, measured on a simulated recovery (`tests/vi_time_varying_iov.rs`):

- **Sample more than once per occasion.** With a single trough per occasion, a systematic decline and an exchangeable per-occasion offset produce the same data; no estimator can separate them.
- **Fit IOV even if you only care about the decline.** Omitting `κ` pushed the residual error up 45% and understated the decline parameter by 11% — the between-occasion variation has to go somewhere, and the trend absorbs part of it.

## Unsupported models

One class is refused up front rather than fitted approximately:

- **Non-Gaussian endpoints (TTE, categorical)** — VI’s data term is the fixed-`η` observation NLL, which scores those rows through a separate channel; fitting them with VI would silently omit their likelihood contribution.

It produces an error naming a method that does work. This is a deliberate asymmetry: a *gradient* the analytic provider cannot supply falls back to finite differences and is still correct, but an *objective* missing part of the likelihood cannot be salvaged.

## Performance note

VI needs `∂/∂η` of the data term for every subject at every iteration. The analytic plan provider covers this for most models — including ODE models, `iiv_on_ruv`, steady-state doses and reset events — and anything it declines falls back to central finite differences, roughly 10–40× slower for that subject. `FitResult$vi$n_fd_subjects` reports how many subjects took the slow path, and a non-zero count raises a warning. It means the fit was slower than it needed to be, not that it was wrong.

The data term’s `∂/∂θ` at the drawn `η` is exact for every model the adjoint recorder serves: one recording of the subject’s predictions with θ as the plan’s inputs and one reverse pass, whatever the number of θ, where a forward difference cost one extra solve per θ. A model whose residual magnitude reads a θ directly keeps the forward difference.

## Reproducing Janssen et al. (2024)

Fitted on their simulated haemophilia A / FVIII dataset (fold 1, `n = 55`, 165 observations), with the same multi-branch deep compartment model — WT → CL and V₁, VWF:Ag → CL, Q and V₂ global — under `method = vi` and `method = focei`.

| Quantity             | True  | **VI** (500 iter) | FOCEI (converged) |
|----------------------|-------|-------------------|-------------------|
| ω²(CL)               | 0.037 | **0.0291**        | 0.0934            |
| ω²(V₁)               | 0.017 | **0.0169**        | **15.81**         |
| corr(CL, V₁)         | 0.45  | **0.393**         | 0.996             |
| σ (additive)         | 0.030 | **0.0305**        | 0.0626            |
| Q                    | 0.15  | **0.164**         | 0.353             |
| V₂                   | 0.75  | **0.828**         | 1.646             |
| OFV (FOCE objective) | —     | **−877.2**        | −689.8            |
| Reported converged   | —     | false             | true              |

VI lands close on every population parameter except `ω²(CL)`, which is 21% low (0.0291 against 0.037) — worth naming rather than rounding into “closely”, because a shortfall in exactly that parameter is the signature discussed under [Reading `Ω` from a deep compartment model](#dcm-omega), and this is a multi-branch network on a dataset with subject-unique covariates. One fold cannot distinguish that from sampling noise; treat it as unresolved rather than as evidence either way. FOCEI’s Ω collapses onto a degenerate ridge — ω²(V₁) roughly 930× the truth at correlation 0.996 — and its residual error is twice too large, reproducing the instability the paper reports.

Two results worth dwelling on. **VI reaches a better point on FOCEI’s own objective than FOCEI does** (−877.2 vs −689.8), measured by the same Laplace machinery through `vi_final_ofv = laplace`. And **FOCEI reports convergence at that degenerate solution while VI reports non-convergence while being far more accurate** — the paper makes the same observation, that the FOCE objective value is a poor convergence indicator here. VI’s flag is the honest one: its ELBO trace was still descending at 500 iterations.

The dataset is not redistributed here — the source repository carries no licence — and the conversion has several silent traps (the `amt` column is 2× the intended dose; the doses need `sim.jl`’s `S1 = 1/1000` scaling; the fold files sample with replacement). The multi-fold harness lives outside this repo.

This is one fold, one replicate, one seed. The paper runs 20 folds × 5 replicates and reports medians with spread; the across-replicate *variability* is half their claim and is not covered here.

## Comparison with NONMEM

On warfarin (10 subjects, 110 observations, 1-cpt oral, lognormal `η` on CL/V/KA, proportional error), all four estimators fit the same file from the same initial estimates:

|  | TVCL | TVV | TVKA | ω²(CL) | ω²(V) | ω²(KA) | σ | OFV |
|----|----|----|----|----|----|----|----|----|
| **NONMEM FOCEI** (`METHOD=COND INTERACTION`) | 0.132695 | 7.73771 | 0.81080 | 0.028588 | 0.009592 | 0.335880 | 0.010565 | **−286.004219** |
| ferx FOCEI | 0.132695 | 7.73771 | 0.81080 | 0.028590 | 0.009592 | 0.335871 | 0.010565 | **−286.004220** |
| ferx AGQ (`n_agq = 9`) | 0.132687 | 7.73746 | 0.81090 | 0.028592 | 0.009592 | 0.336036 | 0.010565 | −285.977 |
| ferx VI (`vi_mc_samples = 128`) | 0.132693 | 7.73775 | 0.81092 | 0.028592 | 0.009587 | 0.335997 | 0.011175 | −285.519 |
| nlmixr2 FOCEI | 0.132738 | 7.73851 | 0.82849 | 0.030642 | 0.010205 | 0.342155 | 0.010574 | −285.947 |

**ferx FOCEI reproduces NONMEM’s FOCEI to six decimal places on the OFV** and to 5–6 significant figures on every parameter. That is what makes the row above it worth reading: the predictor, the dose bookkeeping, the residual model and the objective’s additive constants are pinned against NONMEM, so where VI differs, the difference is the estimator rather than the plumbing.

VI lands on the same solution — `θ` within 0.015%, `Ω` within 0.05%, and its Laplace objective 0.49 units off. The one parameter that misses is `σ`, at **+5.8%**, and the next section explains why: this dataset carries a ~1% proportional residual, which is the one regime where VI’s `σ` stalls. VI’s OFV here is the Laplace objective at the VI estimate (`vi_final_ofv = laplace`), so it is comparable with the rest of the column; `−2·ELBO` never is.

> **WARNING:**
>
> This table starts VI where NONMEM’s control stream starts (`TVCL 0.2, TVV 10, TVKA 1.5, σ 0.02`), and from there it takes **~34 250 iterations** to settle. At the default `vi_iters = 25000` it stops on the ceiling with `TVCL` 4.9% high, reporting `converged: false` and `elbo_tightness_ratio: 2.7` — correctly, and those two fields are the thing to check. If a VI fit reports non-convergence with an `elbo_tightness_ratio` far from 1, raise `vi_iters` before concluding anything about the model. Starting closer (the same model from `0.13 / 8 / 1.0`) needs ~17 500.

The FOCEI rows also pin the objective *convention*: ferx omits `½·n_obs·log 2π`, and so does nlmixr2’s FOCEi `objf`. Its `foceiControl(adjLik =)` switch does not change `objf`, which gave 41.1483038026 with `adjLik` both `TRUE` and `FALSE` on the dataset in [OFV conventions across tools](../model-file/error-model.llms.md#ofv-conventions) (nlmixr2est 7.1.0). The measured offset between the two tools is zero; a mismatch would have shown as `110 · log 2π ≈ 202`. (`adjObf` is the switch of the other estimators’ controls, `emviControl` among them.)

The harness that produces these numbers, including a cross-implementation comparison against nlmixr2 7.0’s `est = "emvi"` — the only other variational-inference implementation in a pharmacometrics package — lives in `tools/vi-emvi-comparison/`. Against `emvi` on this model, ferx agrees to 0.01–0.05% on `θ` and 0.2–0.6% on `Ω`; per-subject, both implementations recover the exact posterior’s *correlations* (from a per-subject NUTS reference), ferx to ≤0.008 and `emvi` to ≤0.20. The reproducible tests are `tests/warfarin_vi_nonmem.rs` (this table) and `tests/vi.rs::vi_recovers_the_agq_solution_on_warfarin`.

> **NOTE:**
>
> The two are not on the same scale, and the difference is a constant rather than a mystery. nlmixr2’s `emvi` reports the ELBO on the **log** scale and drops two per-subject constants that a fully-normalized ELBO carries — the `η`-prior normalizer `−(d/2)·log 2π` and the Gaussian entropy constant `+(d/2)(1 + log 2π)` — which net to `+d/2` each. Both tools drop the observation constant `½·n_obs·log 2π` (the NONMEM convention). So
>
>     ferx_ELBO = viElbo + N·d/2,     and ferx reports −2·ELBO
>
> which on warfarin (`N = 10`, `d = 3`) is `+15`. Read `emvi`’s value off a **tail mean** of its trace, not the last iterate: one iterate of a stochastic optimizer carries the noise of its final step (per-iterate `sd ≈ 1.7` here), enough to put the converted number below the marginal it is supposed to bound. Converted properly, ferx’s bound is the tighter of the two by 1–3 units on this model — though the two fits sit at slightly different parameter vectors, and an ELBO only bounds `−2 log L` at the vector where it was evaluated.

## Residual error and VI’s `σ`

The warfarin file above carries a **~1% proportional residual**, which is not a realistic PK error and is the only regime in which VI’s `σ` misses. Same model, same design, changing only the residual:

| residual | AGQ `σ` (reference) | VI `σ`   | VI − AGQ   | VI iterations |
|----------|---------------------|----------|------------|---------------|
| 1%       | 0.010565            | 0.011149 | **+5.5%**  | 10 875        |
| 3%       | 0.031290            | 0.031555 | +0.85%     | 5 000         |
| 10%      | 0.104005            | 0.104046 | **+0.04%** | 2 125         |
| 25%      | 0.258353            | 0.258362 | +0.003%    | 1 750         |

At any realistic residual, VI reproduces the quadrature reference on every population parameter, and it gets there in a fifth of the iterations. Two practical consequences:

- **`vi_mc_samples` is not the lever.** Going 128 → 512 draws at a 1% residual moves `σ` by 0.8%. Raising the draw count *does* fix the old `vi_mc_samples = 8`, which was 30% high — that is why the default is now 32 — but it does not fix the residual beyond that.
- **The tell is `q`’s contraction.** VI initialises `q` at the prior `Ω`. At a 1% residual the per-subject posterior variance is ~1400× smaller than the prior, and `σ` — coupled to `q`’s width, since posterior width scales with `σ²` — settles before `q` finishes contracting. At 10% the contraction is ~14× and the problem disappears. If you are fitting data with a residual error under ~3%, check `σ` against a `method = laplace` fit before trusting it.

> **NOTE:**
>
> Worth ruling out, since a Gaussian `q` of positive width does pay for that width partly by inflating residual variance. Fixing `θ` and `Ω` at the AGQ estimate and profiling:
>
> | `σ` (FIXed)     | `−2·ELBO`    |
> |-----------------|--------------|
> | 0.010565 (AGQ)  | **−285.924** |
> | 0.011149 (VI’s) | −285.477     |
>
> Lower is tighter, so VI’s own objective is 0.45 units *better* at the value it failed to reach — there is no optimum offset. And started at that optimum with `σ` free, it walks *up* to 0.010832 and reports `converged: true` at a worse bound than where it began. A convergence failure of the `σ` coordinate, not a property of the variational objective.

## References

Janssen A, Bennis FC, Cnossen MH, Mathôt RAA. *Mixed effect estimation in deep compartment models: variational methods outperform first-order approximations.* J Pharmacokinet Pharmacodyn (2024) 51:797–808. <https://doi.org/10.1007/s10928-024-09931-w>

Roeder G, Wu Y, Duvenaud DK. *Sticking the landing: simple, lower-variance gradient estimators for variational inference.* Adv Neural Inf Process Syst 30 (2017).
