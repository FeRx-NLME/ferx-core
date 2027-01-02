# SAEM

> **Maturity: beta** — see [Feature Maturity](../maturity.llms.md) for what this means.

Stochastic Approximation Expectation-Maximization (SAEM) is an alternative estimation method that uses MCMC sampling for random effects instead of MAP optimization. It is more robust to local minima and can handle complex random effect structures, including models with **inter-occasion variability (IOV)**.

## Algorithm Overview

SAEM replaces the deterministic inner loop of FOCE with stochastic sampling, following the Monolix convention with a two-phase step-size schedule.

### References

- Delyon, Lavielle, Moulines (1999). *Convergence of a stochastic approximation version of the EM algorithm.* Annals of Statistics, 94–128.
- Kuhn & Lavielle (2004). *Coupling a stochastic approximation version of EM with an MCMC procedure.* ESAIM: Probability and Statistics 8:115–131.
- Lavielle & Meza (2007). *A parameter expansion version of the SAEM algorithm.* Statistics and Computing 17:121–130.

## Two-Phase Schedule

### Phase 1: Exploration (iterations 1 to K1)

Step size $\gamma_k = 1$. The algorithm explores the parameter space rapidly, with the sufficient statistics being fully replaced each iteration. This allows fast movement toward the basin of the MLE.

Default: 150 iterations.

### Phase 2: Convergence (iterations K1+1 to K1+K2)

Step size $\gamma_k = (k - K_1)^{-\alpha}$, with $\alpha$ = `saem_step_exponent` (default 0.6; see [Step exponent](#step-exponent)). The algorithm performs a decreasing-weight average, with $\sum \gamma_k = \infty$ and $\sum \gamma_k^2 < \infty$, hence $\alpha \in (0.5, 1]$. Those are the step-size conditions of the SAEM convergence theorems (Delyon, Lavielle and Moulines 1999; Kuhn and Lavielle 2004), which give convergence to a stationary point of the likelihood, not necessarily its global maximum, and also ask for an exact M-step on averaged sufficient statistics and for bounded iterates. Not every model’s update meets those, so check a fit from more than one seed or start.

Default: 250 iterations.

#### Step exponent

`saem_step_exponent = α` (default `0.6`, allowed range $(0.5, 1]$) sets the convergence step to $\gamma_k = (k - K_1)^{-\alpha}$ (issue \#3433). Before \#3433 the step was the classical $1/(k-K_1)$, which `saem_step_exponent = 1` restores. With a high fraction of missing information $r$ (a weakly identified variance, such as a frailty $\omega^2$ informed by a few events per subject), $1/(k-K_1)$ forgets the state the exploration phase ended in only like $(k-K_1)^{-(1-r)}$. That state’s noise then stays in the final estimate however long the convergence phase runs. A smaller $\alpha$ forgets it faster, at the price of noisier iterates.

Measured on the `rtte_exponential` reference anchor (exact MLE $\omega^2 = 0.16078$, by adaptive quadrature; the Laplace value is 0.16455), 400 exploration iterations, 20 seeds, macOS arm64:

| `n_convergence` | `saem_step_exponent` | $\omega^2$ mean | sd over seeds |
|-----------------|----------------------|-----------------|---------------|
| 200             | 1 (pre-#3433)        | 0.1521          | 0.0222        |
| 200             | 0.6 (default)        | 0.1603          | 0.0172        |
| 1000            | 1                    | 0.1529          | 0.0201        |
| 1000            | 0.6                  | 0.1593          | 0.0081        |
| 2000 (10 seeds) | 0.6                  | 0.1604          | 0.0036        |

At 200 iterations the default sits 0.1 seed-SE from the MLE, against 1.7 SE below it for $1/k$; `tests/tte_convergence.rs` pins that pair with a 1-SE band. Exploration ends with $\omega^2$ still climbing, so 400 + 200 is short for this anchor, and another seed set can land further off (seeds 21–40 at the default: mean 0.1550, SE 0.0041). The fixed point itself is the exact MLE: started there, with Ω held for 50 iterations and `n_convergence = 10000`, 80 seeds settle at 0.16102 (SE 0.00038), and at fixed (θ, Ω) the E-step chain reproduces the per-subject quadrature moments (#3496, which had compared against the Laplace value and read the gap as an E-step offset). Polyak–Ruppert averaging of the convergence-phase iterates, over the whole phase or only its second half, did not help here (mean 0.1583–0.1604 at 200 iterations), so ferx does not offer it.

The price of the slower decay is noisier final values on short chains. On the sparse combined-error fixture of `tests/saem_combined_error.rs` (additive σ, truth 1.8, seeds 1–8, macOS) the default gives σ_add 1.598 (sd 0.309) at 150 + 250 iterations, against 1.435 (sd 0.225) for $1/k$; at 300 + 700 the spread is smaller than under $1/k$ (1.505, sd 0.153, against 1.523, sd 0.223). Lengthen `n_convergence` before reading much into one seed.

## Per-Iteration Steps

Each SAEM iteration consists of:

### 1. E-Step: Sampling

For each subject, sample from the conditional distribution of random effects:

$$p(\eta_i | y_i, \theta, \Omega, \sigma)$$

Four samplers are available:

#### Metropolis-Hastings (default, `n_leapfrog = 0`)

Two MH kernels run per subject per SAEM iteration (the mixture of Kuhn & Lavielle 2004):

**Kernel 1 — block proposal**: run `n_mh_steps` symmetric random-walk steps $\eta_{\text{prop}} = \eta_{\text{current}} + \delta_i \cdot L \cdot z$, with $z \sim N(0, I)$ and $L = \text{chol}(\Omega)$. This mixes the joint scale efficiently. For **FREM** models the covariate ETAs are near-deterministic (their pseudo-observations pin them to a posterior SD of $\approx\sqrt{\text{EPSCOV}} \ll \sqrt{\Omega_{jj}}$), so a full-scale joint proposal for them is rejected every time and the *joint* acceptance collapses to 0%. Each covariate coordinate is therefore damped in the block move by a factor $\min(1, \sqrt{\text{EPSCOV}}/\sqrt{\Omega_{jj}})$, so the joint step still explores the correlated PK block while the componentwise sweep handles the covariate coordinates themselves. Ordinary (non-FREM) ETAs use a damping factor of exactly 1, i.e. the plain $\text{chol}(\Omega)\,z$ move (issue \#895).

**Kernel 2 — componentwise sweep**: for multi-η models, follow the block move with $\max(2, \lfloor \texttt{n\_mh\_steps} / n_\eta \rfloor)$ sweeps that perturb one coordinate at a time, $\eta_j' = \eta_j + \delta_i^{\text{cw}} \cdot \sqrt{\Omega_{jj}} \cdot z$, holding the others fixed. Because the block proposal is shaped by $\text{chol}(\Omega)$, once $\Omega$ drifts toward a high correlation the block move can only travel along that near-degenerate direction; the single-draw Ω M-step then feeds the correlation back into $\Omega$, and during the $\gamma=1$ exploration phase this compounds into a runaway collapse toward a **near rank-1** $\Omega$ (every off-diagonal correlation $\to \pm 1$, one variance $\to 0$). A componentwise move can always shift a single η independently of $\Omega$’s off-diagonals, so the sampled draws are not forced collinear. The kernel is skipped for single-η models (no off-diagonal to decorrelate).

Both kernels are symmetric in $\eta$, so the proposal density cancels and the acceptance log-ratio is the difference of `individual_nll` values, which encodes the prior $N(0, \Omega)$ plus the observation likelihood.

**Acceptance**: $\min(1, \exp(\text{NLL}_{\text{current}} - \text{NLL}_{\text{prop}}))$. Target acceptance rate: 40%.

**Reported acceptance is combined.** The `mh_accept_rate` column in the optimizer trace (and the verbose banner) is the **combined block + componentwise** rate. Reporting the block kernel alone is misleading for FREM-scale $\Omega$: as above, the block move reads 0% acceptance even when the componentwise sweep is mixing the chain perfectly well. If the *combined* post-burn-in rate stays below 1%, the E-step genuinely is not mixing and SAEM appends a warning to `FitResult.warnings` — the sampled ETAs never moved, so the $\Omega/\sigma$ estimates are unreliable (issue \#895).

#### Choosing `n_mh_steps`

`n_mh_steps` defaults to `auto`: the block count is sized from the dataset as

$$\texttt{n\_mh\_steps} = \mathrm{clamp}\!\left(\left[\,2.5 \cdot \frac{n_{\text{obs}}}{n_{\text{subjects}} \cdot n_\eta}\,\right],\; 6,\; 20\right)$$

i.e. from the observations each random effect has to be informed by. The resolved count and where it came from are printed under `verbose = true`, and an explicit `n_mh_steps = <n>` overrides the rule entirely.

Two scope notes. With `n_leapfrog > 0` the count is **not** ignored: HMC replaces the block kernel for the subjects it can serve, but `n_mh_steps` still governs the MH-fallback subjects *and* still sizes the componentwise sweep, which runs after an HMC proposal as well. And `method = bayes` reads the option but not the rule — under `auto` its η block keeps the historical fixed 20, because the rule is calibrated on SAEM quantities and, per the kernel split below, what makes a low count safe on dense data is SAEM’s componentwise sweep, which that sampler does not run. An explicit count applies to both.

The reason it is not a constant is the step-scale controller. On a sparse population it reaches its 40 % acceptance target at *any* proposal count — measured at 0.39–0.46 on cefepime, vancomycin, busulfan and pembrolizumab for every count from 2 to 20 — so each proposal is worth the same fraction of a move, mixing per iteration is linear in the count, and so is the cost. Twenty proposals then buy nothing that six do not. The one benchmark where extra proposals pay for themselves is the one where the controller *cannot* reach its target: the Emax PKPD model below realises **0.246**, because its conditional $p(\eta_i \mid y_i)$ is far narrower than the $N(0,\Omega)$ prior the proposal is scaled by. Observations per subject per η is the cheapest proxy for that narrowing, which is why the rule reads it.

On that dense model it is specifically **kernel 2** that earns the count, not kernel 1. Breaking the coupling experimentally (6 block proposals with the 10 componentwise sweeps that 20 implies, against 20 block proposals with the 3 sweeps that 6 implies, 6 seeds each) puts the *sweeps* arm on 20’s numbers — `d_final` 0.043 and cross-seed stability 0.045, against 20’s own 0.029 / 0.044 — and the *block* arm on 6’s — 0.102 / 0.138 against 0.091 / 0.132. Raising `n_mh_steps` is how a model asks for more sweeps today, and at equal quality the two spellings cost the same wall here (28.4 s vs 29.0 s), so the rule sizes the block count and lets the sweep count follow ([\#1466](https://github.com/FeRx-NLME/ferx-core/issues/1466) tracks separating them).

Measured on ferx `e7343462`, 6 seeds, 150 + 250 iterations, IS −2 log L from the `imp` readout and `d_final` against a 300/700/40 long run of the same build:

| dataset | obs/η | `auto` | IS −2 log L (auto vs 20) | `d_final` (auto vs 20) | SAEM-stage CPU |
|----|----|----|----|----|----|
| cefepime (458 subj, 3 η) | 0.51 | 6 | 4296.3 vs 4294.9 (seed sd 1–2) | 0.078 vs 0.075 | −35 % |
| vancomycin (100 subj, 3 η) | 0.91 | 6 | 1135.3 vs 1135.0 (sd 0.4–0.9) | 0.037 vs 0.033 | −41 % |
| pembrolizumab (303 subj, 4 η) | 1.02 | 6 | 5983.8 vs 5981.2 (sd 4–10) | 0.179 vs 0.115 | −29 % |
| busulfan (600 subj, 3 η) | 2.92 | 7 | 60044 vs 60045 (sd 3) | 0.040 vs 0.041 | −38…−40 % |
| Emax PKPD (100 subj, 2 η) | 8.0 | 20 | unchanged — the rule returns the old default |  | 0 % |

CPU is the SAEM stage’s user+sys, 3 seeds on an uncontended lane at `--threads 2`. Busulfan’s 7 is quoted as a bracket because the count it resolves to sits between two measured cells (6 → 4.40 s and 8 → 4.23 s, against 7.10 s at 20) whose costs differ by less than the run-to-run spread.

#### Sets of kernels (`saem_kernel = ferx`, `nonmem` or your own)

Each iteration moves every subject’s random effects with one or more kernels. Each kernel leaves the subject’s posterior as it is, so every combination is valid, in any order and number. Take a set by its name, or write your own, in the order the kernels run:

    [fit_options]
      saem_kernel = ferx
      saem_kernel = [population 2, hmc 1, componentwise 1]

A kernel without a number runs once per iteration. A kernel can be listed again, to run it between two others: `[hmc 1, population 1, hmc 1]`.

| kernel | NONMEM | what it does | what it is for |
|----|----|----|----|
| `population` | `ISAMPLE_M1` | a draw from N(0, Ω) or the effects’ own densities, accepted by the ratio of the likelihoods; with occasion effects the η or one occasion’s κ | crossing between far apart parts of a posterior where data are few; rich data accept hardly any |
| `past` | `ISAMPLE_M1B` | a draw from the normal with the mean and covariance of the chain’s own earlier draws | the same, once the chain has seen both parts |
| `jump` | none | a draw at one of a subject’s [several modes](#saem-jump), accepted by its Metropolis ratio; needs `hmc` in the set | moving between explanations of a subject whose data are rich |
| `hmc` | none | one [Hamiltonian transition](#saem-hmc) over all effects | correlated effects, rich data, and a θ without a random effect, which moves together with the η |
| `random_walk` | `ISAMPLE_M2` | a block random walk scaled by Ω | a local move without gradients |
| `componentwise` | `ISAMPLE_M3` | a random walk for one effect at a time | effects that the block walk reaches badly |

| `saem_kernel` | runs |
|----|----|
| `rw` (default) | the block random walk, `n_mh_steps` times, and a componentwise sweep |
| `ferx` | `population 2, jump 1, hmc 1` |
| `nonmem` | `population 2, past 2, random_walk 2, componentwise 2`, NONMEM’s kernels at their default numbers. Lengths, steps and the number of chains stay ferx’s |
| `imh` | [f-SAEM’s kernel](#saem-imh) |

The fit reports what it ran, and the share of each kernel’s proposals that was accepted in the averaging phase, as `saem_kernels` in the `-fit.yaml` and in the fit result. A set of `population` and `past` alone warns where a subject’s chain does not move. `hmc` alone is `saem_kernel = [hmc 1]`; the bare name is refused, because it can miss a part of a posterior.

##### Beside NONMEM and Monolix

Numbers are per subject, iteration and chain, at the defaults of each program (saemix: `nbiter.mcmc = c(2, 2, 2, 0)`): NONMEM runs `ISAMPLE` chains, 2 by default, ferx one unless `saem_chains` asks for more. For the random walks a number counts sweeps over the effects in NONMEM and saemix, as `componentwise` does; `random_walk n` is `n` proposals of the whole block. For the other moves it counts proposals (for `hmc`, transitions). With occasion effects one proposal of `population` redraws one block, the η or one occasion’s κ, not all effects at once: all at once hardly ever fit the data of every occasion.

| move | NONMEM 7.5 | Monolix, saemix | `ferx` | why `ferx` differs |
|----|----|----|----|----|
| draw from the population | 2 | 2 | 2 | the same; the count is theirs, not one picked for scoring best |
| draw from the chain’s own history | 2 | none | none | `hmc` is already scaled to the subject’s own posterior, by its curvature |
| block random walk (saemix: over subsets of the effects) | 2 | 2 | none; `hmc` 1 | gradients exist here, and a trajectory follows correlated effects |
| one-at-a-time random walk | 2 | 2 | none; `hmc` 1 | `hmc` moves every effect at its own scale; adding sweeps gave no more than their extra work |
| jump between a subject’s modes | none | none | 1 | crosses between modes where the data are rich (Pompe et al. 2020, [below](#saem-jump)) |

##### Why `ferx` has these three

Mean distance from the best −2 log L found, 150 + 250 iterations, one chain, 30 seeds, starting near the estimates. Without the population a chain does not leave the part of the posterior it starts in: with one late sample per subject and two volumes that fit it, every fit of `[hmc 1]` is off. Without `hmc` the other models suffer.

| model | `[hmc 1]` | `ferx` | `rw` | `nonmem` | work of `ferx` against `[hmc 1]` |
|----|----|----|----|----|----|
| one effect, one late sample in 40 of 60 subjects | 3.84 | 0.47 | 0.90 | 0.22 | 1.39 |
| absorption and elimination exchanged (flip-flop), IOV | 0.57 | 0.43 | 0.71 | 0.48 | 1.40 |
| `two_cpt_oral_cov` | 0.12 | 0.02 | 2.45 | 2.73 | 1.35 |
| sparse, 300 subjects | 0.74 | 0.72 | 1.42 | 1.16 | 1.36 |
| `warfarin_iov_saem` | 0.002 | 0.002 | 0.88 | 0.15 | 1.37 |
| mixture | 0.026 | 0.017 | 0.71 | 0.54 | 1.01 |
| `emax_pkpd` | 0.000 | 0.000 | 42.3 | 74.4 | 1.13 |

On these models `ferx` is clearly ahead of `[hmc 1]` on the first, and a little on the flip-flop and covariate ones. The `rw` and `nonmem` columns are from an earlier run, made before chains stopped being put on their modes. `nonmem` runs NONMEM’s kernels with ferx’s lengths, steps and one chain, so its column is not what NONMEM would reach.

What `jump` adds, from poor starting values (typical values a factor 3 off; on the first model also the variances a factor 4):

| model              | `population 2, hmc 1`      | `ferx`      |
|--------------------|----------------------------|-------------|
| one late sample    | 0.56 (standard error 0.12) | 0.21 (0.04) |
| `two_cpt_oral_cov` | 9.36 (3.14)                | 3.40 (1.22) |

Where no subject has a second mode, `jump` proposes nothing and costs the searches for one. Componentwise sweeps and f-SAEM’s proposals were tried as a further member and gave no more than their extra work would.

**What no set cures.** From starting values a factor 3 off, subjects with rich data can settle in a wrong part of their posterior that the search does not find, and the population can settle at another optimum. Compare fits from different starting values where that matters.

##### A subject’s modes

A subject can have two or more explanations of its data with deep valleys between them: absorption and elimination exchanged, or a small volume cleared fast and a large one cleared slowly. A trajectory follows the gradient and stays on its side, and with rich data a draw from the population is hardly ever accepted. `jump` proposes at one of the modes found for the subject, each as likely, from a t distribution with 5 degrees of freedom at the mode with its curvature, and accepts by the Metropolis ratio, so each mode gets its posterior mass.

A subject whose mode is not found has no list: where the chain stands is not a mode, and a proposal there would depend on the chain. Modes are looked for by a search at the renewals where the iterations have doubled since the last one: the first from the prior’s centre, each later one from a draw of the prior, so the list can grow over a fit. Each mode found is followed at every renewal. A search counts only where it settles, and two ends are one mode where the mean of their squared Mahalanobis distances by the two curvatures is below 0.5² (the densest end is kept). `hmc` takes its scale from the densest mode.

The main precedent is the sampler of Pompe, Holmes & Łatuszyński (2020, *Ann. Statist.* 48, [arXiv 1812.02609](https://arxiv.org/abs/1812.02609)): local moves with independent proposal jumps to modes found by optimisation, whose starting points may come from the prior, accepted by the exact ratio (their eq. 2.4), where two searches that end within a Mahalanobis distance by the Hessians count as one mode (their 2.2.3, a heuristic there too). Jumping between modes found by optimisation goes back to Tjelmeland & Hegstad (2001, *Scand. J. Statist.* 28:205), of which only the abstract was read for this. ferx differs in that the ratio is over the whole mixture of the two proposals instead of carrying a mode label, there is one such sampler per subject inside SAEM, and a new search is made when the iterations have doubled. That combination is ferx’s own.

The proposal does not depend on where the chain is, so it leaves the posterior as it is whatever it is made of: the four choices (the t distribution’s 5 degrees of freedom, equal shares, the half standard deviation, the search at doubled iterations) bear on how often it is accepted and on the cost, not on what is sampled.

**What it cannot do.** It moves between modes it has found. One that no search ends in stays out of its reach, and it does nothing for a population that has settled at another optimum.

#### HMC at the posterior’s own scale

The kernel `hmc` is one Hamiltonian Monte Carlo transition per subject and iteration, over η and every occasion’s κ together. It has no settings and tunes nothing:

- **Scale.** The Gauss-Newton curvature at each subject’s conditional mode (FOCEI’s) gives coordinates in which its posterior is close to a unit normal, however unequally the data inform the random effects (FREM covariates known to $10^{-3}$, a precise assay).
- **Start.** A chain starts at a draw from $N(\hat z, H^{-1})$, about the lowest mode FOCEI’s cold multi-start finds, and is never put on the mode: that is no draw of the posterior, its residuals are too small, and on sparse data σ follows them down and does not come back. While Ω is held (`omega_burnin`, 20 iterations), each later renewal (iterations 6, 11 and 16) also proposes one draw and accepts it by the Metropolis ratio, for a chain the parameters have left behind: from a t distribution at one of the subject’s modes, or from a broad one of the prior’s scale, each part as likely (with $K$ modes the broad one has $1/(K+1)$). The broad part lets a chain leave a far part of its posterior that the modes’ distributions never reach, such as the other hill of a flip-flop. Where an M-step leaves a chain without any density (outside the support of a bounded random effect), it starts again with a draw as at first, and on the mode only if that draw has no density either. The t’s 5 degrees of freedom, the equal shares and the three proposals (f-SAEM makes one in each of its first 20 iterations) are ferx’s choices. Against the earlier start on the mode, `[hmc 1]` ends 0.21 (standard error 0.06) higher in −2 log L on an older sparse set and `ferx` 0.04 (0.025): half of the former comes from the draw instead of the mode, whose downward bias of the variances happened to help there, and half from the later proposals.
- **Trajectory.** $n$ leapfrog steps of $2\sin(\pi/4n)$, drawn within ±20 %, which on a unit normal end independent of the start; $n$ is 2 up to 34 random effects. Where the posterior is much narrower than at its mode that is too long: a rejected trajectory whose acceptance was below 1/6 is tried again with a fifth of the step and five times the steps, each halved further, to a sixteenth at most, until the energy stays within ln 6 along the way.
- **Renewal.** Mode and curvature are taken again when Ω and σ can have moved the whole way to their targets: every 5 iterations in exploration, 18 times in the averaging phase at the defaults. They depend on the data and the parameters only, never on the chain, so every transition leaves that iteration’s posterior invariant.
- **Statistics.** Each draw is corrected with its gradient, whose mean is known: the averages of η and Ω, and the score that σ takes its step on, keep their expectation and vary less ([derivation](../estimation/saem-hmc.llms.md#saem-hmc-statistics)). Where the likelihood jumps in a random effect (an `if` on one, a lag), the draw is averaged over four points across the jump instead, and the chain [moves to one of them](../estimation/saem-hmc.llms.md#saem-hmc-jump-move).
- **θ without a random effect.** The M-step moves it together with every η along its mode response $d\hat\eta_i/d\theta$: EM on the same likelihood, with the same solutions, and much faster where the random effects can absorb the change. This holds under every residual model. `mstep_damping` caps the step, and `mstep_solver = score_sa` moves only σ and the θ the step has no curvature for.

Sources, alternatives that were measured and derivations: [HMC in SAEM](../estimation/saem-hmc.llms.md).

##### Scope, cost and measurements

**Scope.** A [`density`](../model-file/random-effect-distributions.llms.md) that ends where it is positive (`uniform`, `arcsine`, `loguniform`, `pareto`, `gpd`, also as the margin of a copula) keeps a trajectory from moving at its edge; the random walk then takes `hmc`’s place in the set (`n_mh_steps` proposals and a sweep), `jump` proposes nothing, the other kernels run as listed, and the fit says so. A subject without observations takes part with its prior. A subject whose mode is not found is asked again at every renewal; until then its scale is the curvature at its chain’s state, renewed in the exploration and fixed through the averaging phase, so every averaged draw is from a kernel that leaves the posterior invariant. The random walk serves a chain only where the AD engine has no gradient or curvature at its state: a point where the model has no finite value, or a model built by hand through the Rust API. The fit names the subjects `hmc` never served; `saem_n_subjects_hmc` counts the others. A chain changes between well separated modes only if a trajectory crosses; a warning counts the chains that did not move in the averaging phase.

**Cost.** A gradient is one solve and one reverse sweep, whatever the number of effects; a transition takes two to three, four to five with a very small fixed assay error, where second tries are common. Shifting a mu-referenced θ and its η together leaves the predictions as they are, so the M-step and the next transition use the solve the last one ended on, unless the model reads that θ or η elsewhere too. The first time a step relies on this the fit checks it against new solves. The random walk scores 6 to 20 values.

##### Compared with the random walk

Gap in −2 log L to the best value over all fits of a model (median over 20 seeds for `hmc` and 20 to 40 for `rw`, scored by adaptive quadrature or importance sampling, with a fixed assay error by an integral that is exact in the absorption rate), and the instructions of a fit, at the default 150 + 250 iterations:

| model | gap `rw` | gap `hmc` | within 0.5, `rw` / `hmc` | 10⁹ instructions, `rw` / `hmc` |
|----|----|----|----|----|
| warfarin, closed form / ODE | 0.01 / 0.01 | 0.00 / 0.00 | 40 of 40 / 20 of 20 | 0.8 / 0.4, 1.4 / 0.6 |
| FREM, two covariates | 0.01 | 0.00 | 20 / 20 of 20 | 2.9 / 0.8 |
| occasion effects | 0.66 | 0.10 | 17 of 40 / 20 of 20 | 3.2 / 0.8 |
| FREM, two covariates, occasion effects | 1.8 | 0.10 | 0 / 19 of 20 | 45.6 / 4.9 |
| two compartments, covariates | 0.55 | 0.05 | 19 of 40 / 19 of 20 | 3.3 / 2.1 |
| power covariate effect | 0.42 | 0.01 | 21 of 40 / 20 of 20 | 5.5 / 2.6 |
| `mm_oral`, two θ without η | 6.8 | 0.00 | 1 / 20 of 20 | 14.5 / 4.8 |
| `emax_pkpd` | 62 | 0.02 | 1 / 20 of 20 | 4.5 / 0.7 |
| fixed assay error 0.3 % | 0.25 | 0.19 | 14 / 17 of 20 | 1.4 / 1.4 |
| fixed assay error 0.03 % | 4.6 | 0.14 | 1 / 17 of 20 | 1.4 / 1.6 |
| sparse, 3 η | 2.5 | 1.8 | 0 / 0 of 20 | 15.7 / 8.4 |
| 11-state ODE, 12 η | 3.7 | 2.2 | 0 / 0 of 20 | 47.8 / 10.6 |
| `tte_gompertz`, events alone | 0.75 | 0.27 | 7 / 16 of 20 | 0.95 / 1.3 |
| `rtte_weibull_reset`, events alone | 0.15 | 0.02 | 20 / 20 of 20 | 7.2 / 5.6 |
| `pktte_joint`, PK and an event | 0.21 | 0.01 | 16 / 20 of 20 | 23.1 / 4.9 |
| `count_nb`, counts | 0.48 | 0.01 | 10 / 20 of 20 | 13.3 / 3.8 |

With a 0.3 % assay error 49 of 60 fits came within 0.5. Measured before the second try took its present form, which changed the fits of neither model beyond the noise: on 100 more seeds of the two-compartment model with covariates 94 fits came within 0.5, the largest gap 1.6, and on 35 more seeds of the 11-state model the two kernels were equal in quality (difference 0.14 \[−0.48, 0.81\]), `hmc` at a quarter of the work.

The table was measured before the averaged statistics were corrected with the gradients. With them, on the same 20 seeds, the median gap is 0.00 on occasion effects, 0.04 on two compartments with covariates, 0.14 on `tte_gompertz` and 1.6 on the 11-state model, for 1 % less to 4 % more work; with a 0.03 % assay error it is not measurably different.

##### Longer runs with `hmc`

The defaults are 150 + 250 iterations. Median gap in −2 log L to the best fit found, by `n_exploration` + `n_convergence`, over 6 seeds each, so small differences are within the noise. (Measured before the averaged statistics were corrected with the gradients.)

| model | 150 + 250 | 150 + 1000 | 400 + 1000 | 1000 + 250 | 1000 + 1000 |
|----|----|----|----|----|----|
| two compartments, covariates | 0.06 | 0.007 | 0.02 | 0.05 | 0.03 |
| occasions | 0.09 | 0.03 | 0.03 | 0.10 | 0.02 |
| sparse | 1.39 | 0.76 | 0.29 | 0.52 | 0.28 |
| 11-state ODE, 12 subjects, 12 effects | 1.49 | 0.75 | 1.93 | 2.34 | 2.00 |

- **For a final fit, lengthen `n_convergence` first.** 150 + 1000 is better on all four models, for 2.1 to 2.6 times the work.
- **With sparse data, lengthen `n_exploration` as well.**
- **With few subjects and many random effects, do not under the random walk.** On the 11-state model small variances shrank towards zero in fits with a long exploration phase: with a constant step the noise of ω² acts as a penalty on its logarithm. Under `hmc` the corrected draws take most of that away: after 900 + 250 iterations fits of that model end 0.18 above the best on average, 4.3 before the correction (10 seeds).
- **`saem_step_exponent = 1`** (equal weights) came closer to the best on three simple covariate models at 2000 + 1000 iterations (mean gap 0.001 to 0.009 against 0.004 to 0.031, 8 seeds), but was worse than the default 0.6 on three of the four models above at 1000 + 1000.

#### HMC (Hamiltonian Monte Carlo, `n_leapfrog > 0`)

When `n_leapfrog` is set to a positive integer (e.g. `3`), one HMC proposal replaces the `n_mh_steps` MH proposals per subject per iteration. HMC uses the gradient of the individual NLL to make longer, more directed moves through the posterior:

$$H(\eta, p) = \text{NLL}(\eta) + \tfrac{1}{2} \|p\|^2$$

with momentum $p \sim N(0, I)$ and a standard velocity Störmer-Verlet (leapfrog) integrator. Acceptance is on $\Delta H$, targeting ~65% acceptance.

**Requirements**: an analytical PK model (no ODE). The HMC gradient is the exact analytic `Dual2` η-gradient (the same one FOCEI uses). A warning is emitted if `n_leapfrog > 0` but the model is out of the analytic provider’s scope.

**Per-subject fallback to MH**: `hmc_step` silently falls back to MH for a subject when any of the following conditions hold: - The model uses an ODE (`[odes]` block present) - The model has no analytical PK path (no `tv_fn` — pure ODE-only models) - The Ω matrix has a non-finite log-determinant (degenerate variance) - The model is outside the analytic gradient’s scope (time-varying covariates, oral infusion, SS+reset, or LTBS). A η-dependent expression `obs_scale` is served analytically (since \#486), so on a closed-form model it takes the HMC path — only LTBS combined with it falls back to MH.

In a single run with `n_leapfrog > 0`, different subjects can therefore use different samplers. The acceptance rate reported in verbose output and the optimizer trace is an aggregate across all subjects; in mixed HMC/MH runs the target (65% for HMC, 40% for MH) may not be meaningful for the aggregate. The `n_mh_steps` option governs the number of proposals for MH-fallback subjects even when `n_leapfrog > 0`.

#### f-SAEM independent MH (`saem_kernel = imh`)

`saem_kernel = imh` replaces kernel 1 — the `n_mh_steps` block random-walk proposals — with `saem_imh_proposals` (default 2) draws from an **independent** proposal built for each subject (Karimi, Lavielle & Moulines, *CSDA* 2020):

$$q_i(\eta) = (1-\alpha)\,N\!\left(\hat\eta_i,\; c\,\Gamma_i\right) + \alpha\,N(0, \Omega),
\qquad \Gamma_i^{-1} = H_i^\top R_i^{-1} H_i + \tfrac12 \tilde C_i^\top \tilde C_i + \Omega^{-1}$$

centred on the subject’s conditional mode $\hat\eta_i$ with the FOCEI curvature at that mode — assembled by the same code the FOCEI objective takes its log-determinant from, from the exact η-Jacobian (the closed form’s, or the dual ODE walk’s on an ODE model). The mode is tracked by warm-started Gauss-Newton steps and the proposal rebuilt every `saem_imh_refresh` (default 5) iterations; once the mode is tracked a rebuild costs one η-gradient and one η-Jacobian and no NLL evaluation. The search is seeded from the previous centre, or from the prior mean $\eta = 0$ on the first build, and never from the chain’s current state: Gauss-Newton is capped at five steps and can stop short of the mode, and a centre that depended on the current $\eta$ would void the correction below. Because the proposal does not depend on the chain’s current state, the proposal density no longer cancels, and the acceptance ratio carries it: $\log\alpha = [\text{NLL}(\eta) - \text{NLL}(\eta')] + [\log q(\eta) - \log q(\eta')]$. Both NLLs come from the same evaluation the random walk scores, so the two kernels target the same conditional, and a subject whose curvature cannot be built takes the random walk until its next scheduled refresh.

The componentwise sweep (kernel 2) still runs after it — it is the anti-collapse device for a block Ω, and an IMH proposal is not a substitute (`tests/saem_block_omega_collapse.rs` runs under both kernels). The random walk’s step-scale controller never reads the IMH kernel’s acceptance (≈0.8 is not on the random walk’s 0.40 scale).

Three details carry the design:

- **The defensive component** ($\alpha$ = `saem_imh_defensive`, default 0.05). On `CL = TVCL·exp(η)` with informative data the conditional can be far flatter than its curvature at the mode: on a measured subject the mode sits at $\eta_{CL} = 1.5$ with a Laplace SD of 0.074, so $\eta = 0$ is 20 proposal SDs out while scoring only 15 objective units above the mode, and a pure Laplace proposal accepts **0 of 200** moves from there. Mixing in the prior bounds the importance ratio and unsticks it. The main component is also inflated by a fixed $c = 1.2$.
- **Two gates, decided before the run.** Scope: an analytical PK or ODE model whose η-gradient and η-Jacobian the adjoint’s recorder serves exactly (an ODE model whose right-hand side and readout the dual ODE walk covers, an SDE included; an ODE the walk declines is out), and none of IOV, `iiv_on_ruv`, mixture, FREM, `block_sigma`, M3, non-Gaussian endpoint or LTBS. Information: at least `saem_imh_min_obs_per_eta` (default 2.0) mean observations per subject per η — below that the conditional is barely narrower than the prior, and the kernel’s premise does not hold. A declined fit runs `rw` with a warning that names the reason; the startup banner’s `sampler:` line reports the same decision.
- **No clock reaches the estimates.** The kernel’s cost per subject-iteration depends on the model — an η-gradient measured at ~3 NLL evaluations on a closed-form 2-cpt model and ~22 on one whose clearance reads `TIME` — and the fit reports it as a warning when it exceeds 1.5× the random walk it replaced, but never switches kernel on it, so a seeded fit is reproducible.

##### Measured

ferx `f8955c24` against the same commit with `saem_kernel = imh`, 6 seeds, 150 + 250 iterations, one thread, one uncontended lane with the arms interleaved per seed, on macOS arm64. Likelihood is the importance-sampled −2 log L (`method = [saem, imp]`, `imp_eval_only`, 3000 samples, fixed IS seed); Δ is paired by seed against `rw`, negative is better; CPU is user+sys of a SAEM-only run.

| bench | obs/η | CPU vs `rw` | Δ IS −2LL, `imh` | Δ, `imh` + `score_sa` | seed sd, `rw` → `imh` |
|----|----|----|----|----|----|
| warfarin (10 subj, 3 η) | 3.67 | −40 % (0.033 → 0.020 s) | −0.000 ± 0.002 | −0.001 ± 0.001 | 0.001 → 0.002 |
| busulfan, first 100 | 2.31 | −2 % | **−2.20 ± 1.18 (6/6)** | **−3.39 ± 1.26 (6/6)** | 1.26 → 0.37 |
| busulfan 600, TVQ fixed | 2.92 | −9 % | −0.38 ± 1.03 | +0.51 ± 1.24 | 1.28 → 0.57 |
| busulfan 600, TVQ free | 2.92 | −3 % | **+5.16 ± 5.44 (1/6)** | −1.97 ± 5.37 | 2.29 → 3.98 |

What this says:

- **It is a quality lever, not a speed lever.** The speed programme measured −40…−50 % CPU against a random walk of 20 proposals; since `n_mh_steps = auto` (#1468) the random walk spends 6–9, and on busulfan the two kernels cost the same to within the run-to-run spread. (Warfarin’s −40 % is two 10 ms timer ticks.)
- **Where it pays** is a data-rich model whose random effects carry all the structure: on the 100-subject busulfan subset it is better on every seed and 3.4× tighter across seeds, and lands where NONMEM 7.5.1’s SAEM does — ferx’s importance-sampled −2 log L at NONMEM’s own SAEM estimates (three seeds) is 7531.0, 7531.8 and 7532.1, against 7533.8 ± 1.3 for `rw` and 7531.6 ± 0.4 for `imh`.
- **Pair it with `mstep_solver = score_sa` when a θ has no η.** With busulfan’s `TVQ` free, `imh` alone is worse: TVQ, which the M-step estimates from one draw per iteration, spreads 9.2–12.0 across seeds against 9.2–10.2 under `rw`, because near-independent draws move a single-draw maximiser further each iteration. `score_sa` averages the score rather than the maximiser, and the pairing is tie-or-better on all four benches. It costs CPU on busulfan (+9…+25 %), which `score_sa` alone does too (+11…+37 %). A fit that runs `imh` with such a θ under `bobyqa` says so in its warnings.
- **Where it does not run.** The information gate declines the sparse benches — cefepime 0.51 obs/η, pembrolizumab 1.02. ODE models were out of scope when this table was measured; they are in scope since \#2639, measured below.

##### ODE models

Since \#2639 the kernel runs on ODE models: the refresh’s η-gradient and η-Jacobian come from the adjoint’s dual ODE walk, the same recorder that gives FOCEI its exact inner gradient there. Same protocol as the table above (6 seeds, 150 + 250 iterations, IS −2 log L at 3000 samples, fixed IS seed, Δ paired by seed against `rw`, negative is better), ferx `177e5877`, measured on **Linux** aarch64 (glibc 2.41, Docker): one lane, one thread, every arm interleaved per seed, nothing else running in the container VM (load average 2.0–2.1 throughout). CPU is user+sys of the whole `[saem, imp]` run, so it includes the IS stage both arms share.

| bench | Δ IS −2LL, `imh` | Δ, `imh` + `score_sa` | seed sd, `rw` → `imh` | CPU vs `rw` |
|----|----|----|----|----|
| busulfan first 100, closed form (control) | −2.25 ± 1.22 (6/6) | −3.06 ± 1.30 (6/6) | 1.27 → 0.39 | −1 % |
| same, `[odes]`, `ode_method = rk45` | **−2.43 ± 1.69 (6/6)** | **−2.95 ± 0.62 (6/6)** | 1.44 → 0.36 | −3 % (19.5 → 18.9 s) |
| TMDD QSS (60 subj, 1 η, 6 θ without η) | +0.05 ± 1.02 (4/6) | not comparable | 0.72 → 0.93 | −27 % |

- **The busulfan ODE twin carries the analytic result over.** Integrated by RK45, it gains as much as the closed form does, on every seed, at the same CPU. Left on `ode_method = auto` the twin is solved exactly by the matrix exponential and reproduces the closed form’s numbers, so it is not an ODE bench. ferx’s IS −2 log L at NONMEM 7.5.1’s own SAEM estimates on that model (three seeds, \#1449) is 7531.1, 7531.9 and 7532.1 on the RK45 twin; `imh` reaches 7531.5 ± 0.4, `rw` 7533.9 ± 1.4.
- **TMDD is a tie, at three quarters of the CPU.** It is the θ-without-η case on a genuinely nonlinear three-state model: six of its seven θ are moved by the single-draw M-step, and the fit warns about running `imh` with them under `bobyqa`, as it does on busulfan with `TVQ` free. A macOS run of the same arms leaned the other way (+0.78, 2/6), so read the row as no gain rather than as a win. The `score_sa` remedy does not apply here: on macOS it did not converge on this model under either kernel (IS −2 log L 4830–9864 against 4762), so that column was not repeated. NONMEM’s SAEM (`ISAMPLE=2`, same starts) does not converge on it either — V1 collapses to 0.01 and three θ end at their initial values — so there is no external reference for this row.
- **Cost.** The kernel’s cost report (`imh_cost_warning`) fired on none of the 30 `imh` fits: one dual ODE sweep for the η-gradient and one for the η-Jacobian amortise over the `saem_imh_refresh` interval as they do on the closed form.

The E-step sampling is parallelized across subjects using Rayon.

The startup banner reports the resolved E-step kernel on a `sampler:` line, e.g. `sampler: Metropolis-Hastings random walk` or `sampler: HMC (3 leapfrog steps, Dual2 analytic gradients)`. If `n_leapfrog > 0` but HMC is unavailable (an ODE model, or one outside the analytic gradient’s scope), the line says so and reflects the MH fallback. Because SAEM is sampling-based rather than gradient-driven, it does not print the `gradient:` line that FOCE/FOCEI use — the `gradient_method` option only governs the inner EBE/Hessian step (used for diagnostics, and consumed by a following `imp` stage), not the SAEM iterations themselves.

### 2. Stochastic Approximation Update

Update the sufficient statistic for $\Omega$:

$$S_2 \leftarrow (1 - \gamma_k^\Omega) \cdot S_2 + \gamma_k^\Omega \cdot \frac{1}{N} \sum_{i=1}^{N} \eta_i \eta_i^T$$

**Damped Ω step.** The θ M-step uses the full $\gamma_k$ (1.0 during exploration), but the Ω sufficient statistic uses a *capped* step $\gamma_k^\Omega = \min(\gamma_k, 0.1)$. With the kernel `hmc` the cap is 0.1 divided by the square root of the share of the noise that the corrected draws leave, at most 1, and the convergence phase goes on from it ([derivation](../estimation/saem-hmc.llms.md#saem-hmc-exploration)). With the full $\gamma=1$, Ω would be overwritten every exploration iteration by a single warm-started, not-yet-equilibrated MCMC draw; for a correlated block that one snapshot is biased toward the chain’s current correlation, and the bias feeds back through $\mathrm{chol}(\Omega)$ into the next proposal — the same rank-1 runaway the componentwise kernel guards against, here attacked from the M-step side. Capping the Ω learning rate during exploration averages those draws (Robbins-Monro) and breaks the feedback while θ still moves at full speed. The cap applies during exploration only. Except where `hmc` goes on from it, it is lifted in the convergence phase and Ω uses the full decaying $\gamma_k = (k-K_1)^{-\alpha}$ — the same Robbins-Monro schedule as θ — so the SA estimate settles correctly (by then the chain is equilibrated, so the single-draw overwrite risk no longer applies).

**Damped σ step.** The residual σ that rides the numerical M-step gets its own capped step, $\gamma_k^\sigma = \min(\gamma_k,\,0.2,\,\gamma_k^\theta)$, applied to $\sigma^2$ rather than to $\log\sigma$ (issue \#1445). Until then it was the one SAEM statistic with no stochastic approximation at all — assigned outright in both phases — so the reported σ was a single draw of the M-step maximiser rather than its average. The cap is on in **both** phases, which is what distinguishes it from the Ω step: Ω accepts the $\gamma=1$ assignment at the first convergence iteration because $(1/N)\sum_i \eta_i\eta_i^T$ over $N$ subjects is a well-determined statistic, while the σ maximiser of a *minority* variance component is not. The additive half of a `combined(PROP, ADD)` model on sparse data is exactly that: its single-draw conditional maximiser is boundary-heavy, so an assigned σ reports whichever value the last iteration happened to draw. Once $(k-K_1)^{-\alpha} \le 0.2$ the cap no longer binds and the full decaying $\gamma_k$ takes over, which is what lets the SA estimate settle: from $k-K_1 = 15$ at the default $\alpha = 0.6$, from $k-K_1 = 5$ at $\alpha = 1$. Averaging on the variance scale is deliberate — it is the scale the [scalar residual sufficient statistic](#scalar-residual-error-update) already averages on, and a geometric mean of a sequence with mass near zero collapses where the arithmetic mean of $\sigma^2$ does not (measured: $\log\sigma$ averaging leaves the \#1445 fixture’s $\sigma_{\text{add}}$ at 0.47 against a truth of 1.8, where the $\sigma^2$ average reaches 1.4). The third term is one-sided: σ never steps *faster* than θ, but the two are not always equal. They are equal during **exploration** whenever `mstep_damping` is at or below 0.2 (the `iiv_on_ruv` default of 0.03 is), and in the convergence phase once $(k-K_1)^{-\alpha} \le 0.2$. They differ over the hand-off iterations before that — $k-K_1 \in \{1,\dots,14\}$ at the default $\alpha = 0.6$, where θ takes 1, 0.66, 0.52, …, 0.205 while σ takes 0.2 ($\{1,2,3,4\}$ at $\alpha = 1$) — and during exploration for any `mstep_damping` above 0.2, where σ is the slower of the two. So no configuration, `iiv_on_ruv` included, is bit-identical to before; what is preserved is that σ is never given a larger step than the θ it shares a maximiser with.

#### Which σ components the exploration cap applies to

Since issue \#1464 the exploration half of that cap is **per component**. The cap protects a variance component that the data identify only weakly. For one the data pin down, it only slows σ’s exploration trajectory. That trajectory reaches every θ without an ETA through the same frozen-η objective the numerical M-step maximises. At each exploration M-step ferx computes the standard error of $\log\sigma_k$ under that objective, from the inverse of the σ–σ block of its expected information at the current draw:

$$I_{ab} = \tfrac12 \sum_j \frac{\partial V_j/\partial\log\sigma_a \;\, \partial V_j/\partial\log\sigma_b}{V_j^2}.$$

The block is inverted rather than read off its diagonal, so two components the data cannot tell apart both read as weak. A component with $\mathrm{SE}(\log\sigma_k) \le 0.10$ takes θ’s step, $\min(\gamma_k, \gamma_k^\theta)$, and keeps the guarantee that σ never steps faster than θ. Every other component keeps the 0.2 cap. The convergence hand-off is unchanged for every component.

That standard error is how far one draw’s maximiser of the component can wander, in log units. Measured along 6-seed fits, cefepime’s additive term reads 0.15–0.24 throughout exploration. Busulfan’s additive term starts at 0.64 from its 1.0 initial estimate (a minority at that point, so it is correctly held) and falls to 0.06 once it has grown to its converged ~28. Every proportional term reads 0.01–0.03. On importance-sampled −2 log L over the same 6 seeds, against the cap on every component:

|  | cefepime (run64) | busulfan, 600 subjects | busulfan, `TVQ` FIX |
|----|----|----|----|
| release at SE ≤ 0.10 (shipped) | −0.2 | **−15.6** | −5.9 |
| release every component | +1.0 | −14.3 | −4.7 |

The table hides the readout that fails. Releasing every component puts cefepime’s `ADD_ERR` at 0.051 and 0.104 on two seeds in six, which is \#1445 again. The shipped gate keeps all six at 1.22–1.41, up from 1.10–1.25 with the cap everywhere and closer to NONMEM FOCEI’s 1.550 on the same data. On busulfan the no-ETA `TVQ` moves from 11.7–15.3 to 8.8–11.5; the `TVQ`-FIX control sits at 8.44.

The release applies only in the plain Gaussian scope of [`mstep_solver = score_sa`](#saem-mstep-jensen), and not to `iiv_on_ruv` models. An `iiv_on_ruv` σ shares a ridge with ω_RUV, and the conditional standard error misreads that ridge. Outside that scope the schedule is the \#1445 one unchanged.

### 3. M-Step for Omega (Closed Form)

$$\Omega_k = S_2$$

with structurally-zero entries (cross-block off-diagonals, standalone-vs-block off-diagonals, and all off-diagonals in a fully-diagonal Ω) zeroed out — the SA accumulator $(1/N) \sum_i \eta_i \eta_i^T$ is dense by construction, but the model declares which entries are free parameters. Without this projection the chain feeds spurious sampling correlations into the next iteration’s MH proposal Cholesky and Ω drifts toward rank-deficiency. Free diagonals are then floored at `1e-6` to keep them away from zero (which would collapse the per-eta proposal scale `δ·chol(Ω)`); this floor does not by itself guarantee positive-definiteness of a full block Ω.

**Burn-in.** This M-step is suppressed for the first `omega_burnin` iterations (default 20, clamped to `n_exploration`): Ω is held at its starting value while the MH chain warms up. The MH proposal scale is $\delta_i \cdot \mathrm{chol}(\Omega)$, so Ω and the sampler are coupled. On sparse data (few observations per subject) a cold-start chain (η = 0, only `n_mh_steps` proposals) produces a tiny $(1/N) \sum_i \eta_i \eta_i^T$; with $\gamma_1 = 1$ the M-step would install that as Ω on iteration 1, shrinking the proposal, which keeps the chain near zero — a self-reinforcing collapse that dumps between-subject variability into the residual error. The SA statistic $S_2$ is still refreshed each burn-in iteration (at the damped rate $\gamma_k^\Omega$, so it is a running average of the warming chain), so the first Ω update after burn-in reflects the warmed-up chain rather than the cold-start spread. Set `omega_burnin = 0` to disable the burn-in; note that the damped Ω step above now also guards this cold-start collapse on its own (it is a strict generalisation — continuous rather than for the first `omega_burnin` iterations only), so disabling the burn-in no longer reproduces the collapse by itself.

#### Parameter expansion (`saem_px`)

> **Maturity: experimental** — `saem_px` is new in 0.5.0, off by default, and checked on a small number of anchors only. It roughly doubled fit time on the anchors measured. The option and its behaviour may change. SAEM itself stays **beta**. See [Feature Maturity](../maturity.llms.md).

When the data say little about each η (high shrinkage), Ω converges slowly: each iteration the draws move only a fraction $1-r$ of the way toward the data’s answer, where $r$ is the fraction of missing information. On the `rtte_exponential` frailty anchor ($r \approx 0.98$, 44 % shrinkage) that leaves ω² still climbing when exploration ends, and with the exploration cap of 0.1 on the Ω step it closes only about $0.1\,(1-r)$ of the remaining gap per iteration.

`saem_px = true` adds the parameter expansion of PX-SAEM (Lavielle & Meza 2007, after Liu, Rubin & Wu 1998). Write $\phi_i = \mu + a\,\eta_i$ with a working scale $a$. After each update of $S_2$, for every eligible η, $\log a$ takes one Newton step on the data $-\log L$ at the current draws, three population passes, damped by the Ω step $\gamma_k^\Omega$. The result is mapped back: $\eta_i \leftarrow a\,\eta_i$ and $S_2 \leftarrow A S_2 A$, so the Ω M-step reads $a^2\omega^2$. The slope at $a=1$ has posterior expectation $N - \sum_i E[\eta_i^2]/\omega^2$, zero exactly where Ω’s own score is. So the expansion changes the path, not the fixed point. The curvature is a stochastic-approximation average over iterations, not each iteration’s own: the latter grows with the spread of the same draws, and dividing by it biased ω² upward (0.179 against an exact MLE of 0.1608 at the end of 400 exploration iterations, 40 seeds).

Eligible: an η that is mu-referenced, by one θ or by a [covariate group](#saem-mstep-covariate-mu-ref), is not FIX, and has no free covariance in Ω. Others are left alone and named in a warning; IOV, mixture and FREM models are not expanded at all.

`rtte_exponential` (`rtte_exp.ferx`, 400 + 200 iterations, macOS arm64; exact MLE ω² = 0.16078, Laplace 0.16455). The exploration rows do not depend on the [step exponent](#step-exponent); the 400 + 200 rows give it:

| setup | plain SAEM ω² (SE) | `saem_px` ω² (SE) |
|----|----|----|
| end of exploration, 150 iterations, seeds 1–40 | 0.1241 (0.0026) | 0.1676 (0.0032) |
| end of exploration, 400 iterations, seeds 1–40 | 0.1535 (0.0031) | 0.1616 (0.0025) |
| 400 + 200, α = 1, seeds 1–20 | 0.1521 (0.0050) | 0.1677 (0.0033) |
| 400 + 200, α = 1, seeds 21–40 | 0.1518 (0.0039) | 0.1654 (0.0027) |
| 400 + 200, α = 0.6 (default), seeds 1–20 | 0.1603 (0.0039) | 0.1644 (0.0017) |
| 400 + 200, α = 0.6 (default), seeds 21–40 | 0.1550 (0.0041) | 0.1647 (0.0020) |
| 400 + 2000, α = 0.6 (default), seeds 1–20 | 0.1584 (0.0013) | 0.1605 (0.0009) |

`saem_px` reaches the neighbourhood of the MLE far sooner, but at 400 + 200 it overshoots: its 20-seed means sit 1–2.2 SE above the exact 0.16078 (they were tuned against the Laplace value 0.16455, which \#3496 found had been read as the exact MLE). With a longer convergence phase it lands within one SE, where plain SAEM is still 1.8 SE low, and started at the MLE it stays there (40 seeds, `n_convergence = 10000`: 0.1611, SE 0.0004). At the default α its seed-to-seed spread is about half that at α = 1. Each fit took 0.2 s against 0.1 s. Other SAEM anchors, three to five seeds each against the same seeds without it (measured at α = 1, before \#3433 changed the default):

| anchor | expanded | what moved |
|----|----|----|
| `covmuref_additive_saem`, `covmuref_power_saem` | `ETA_CL`, `ETA_V` | nothing beyond seed spread |
| `covmuref_shared_saem`, `covmuref_anchor_a_saem` | all five | nothing beyond seed spread (SAEMOBJ means −2187.5 → −2189.4 and −2195.2 → −2193.9) |
| `saem_additive_mu` | `ETA` (additive) | nothing beyond seed spread |
| `logit_fraction_saem` (ODE) | all three | ω²(logit FR1) 0.166 → 0.178; NONMEM SAEM 0.1828 |

The cost is three population passes per expanded η per iteration: fit time roughly doubled on these fast analytic and ODE anchors (0.2 → 0.4 s with five ETAs, 0.3 → 0.6 s on the ODE anchor). The option stays off by default until it has been measured more widely.

### 4. M-Step for Theta and Sigma (Optimization)

Minimize the conditional observation negative log-likelihood with ETAs held fixed:

$$\sum_{i=1}^{N} \sum_{j=1}^{n_i} \left[ \frac{1}{2} \log V_{ij} + \frac{1}{2} \frac{(y_{ij} - f_{ij})^2}{V_{ij}} \right]$$

#### Closed-form EM update for mu-referenced thetas

When `mu_referencing = true` (the default), ferx detects mu-referenced parameters from the `[individual_parameters]` block and applies the **closed-form EM update** for those thetas instead of running NLopt:

$$g(\theta_j) \leftarrow g(\theta_j) + \gamma_k \cdot \overline{\eta_j}$$

where $\overline{\eta_j} = (1/N) \sum_i \eta_{i,j}$ is the empirical mean of the post-MH random effects for the eta paired with $\theta_j$, and $g$ is the mu-scale link. For a mu-referenced model where $P_i = g^{-1}(g(\theta) + \eta_i)$ with $\eta_i \sim N(0, \omega^2)$, this is exactly the M-step that maximises the complete-data log-likelihood, scaled by the SA step size $\gamma_k$ — and it is *link-independent*: the same shift is the maximiser for $g = \log$, $g = \mathrm{id}$ and $g = \mathrm{logit}$ alike. After the update the etas are re-centred by the same shift so they remain deviations from the new $g(\theta_j)$.

Under a `block_omega` the mean of each eta is the joint maximiser only if every eta it correlates with has a typical value that can move too. Beside etas $N$ whose typical value is `FIX`, sits on a bound or has no shift, the maximiser for the moving ones $J$ is

$$\overline{\eta_J} - \Omega_{JN}\,\Omega_{NN}^{-1}\,\overline{\eta_N},$$

and that is the step ferx takes. `imp`, `impmap` and `[mixture]` models take the same one.

What decides eligibility is therefore not the link but whether the **packed** theta — the quantity the optimiser actually steps — *is* $g(\theta)$. ferx packs a theta as $\log \theta$ when its lower bound is non-negative and as $\theta$ otherwise, so:

| Form | mu scale $g(\theta)$ | Closed-form EM update |
|----|----|----|
| `P = THETA * exp(ETA)`, `exp(log(THETA) + ETA)` | $\log \theta$ | yes (theta is log-packed) |
| `P = inv_logit(THETA + ETA)` | $\theta$ | yes — a logit-scale theta has a negative lower bound, so it is packed as-is (#918) |
| `P = inv_logit(logit(THETA) + ETA)` | $\mathrm{logit}\,\theta$ | no — no packing has that scale |
| `P = THETA + ETA` | $\theta$ | yes, on the natural scale whatever the packing — see [additive mu-references](#saem-mstep-additive) (#2540) |

The excluded form is still mu-referenced (it still centres the inner/E-step search); it just takes the numeric M-step. This matters most for bounded $(0,1)$ parameters — bioavailability, pathway fractions, $E_{max}$ fractions — in models that also carry IIV on the residual error, where the numeric M-step works from noticeably noisier conditional samples: declare the theta on the logit scale (`theta LOGIT_F(-0.477, -10.0, 10.0)`) and write `F = inv_logit(LOGIT_F + ETA_F)`.

The packing rule cuts both ways, and a mismatch is reported rather than silently routed: a lognormal theta declared with a *negative* lower bound is packed on the identity scale, and a logit-scale theta declared with a *non-negative* lower bound (`theta LOGIT_F(0.5, 0.0, 5.0)`) is packed on the log scale. Neither packed value is the mu, so the closed form does not apply; SAEM and IMP/IMPMAP estimate such a theta through the numerical M-step and emit an advisory naming it, with the bound to change. Under `mu_referencing = false` **SAEM** runs no closed-form shift at all and suppresses the advisory; single-population IMP/IMPMAP is different — its shift is EM-mandatory, so it runs (and advises) independently of that option, as [the IMP/IMPMAP page](../estimation/impmap.llms.md) describes.

A theta that anchors **more than one** eta (`F1 = inv_logit(LOGIT_F + ETA_F1)` *and* `F2 = inv_logit(LOGIT_F + ETA_F2)`, or the lognormal `CL = TVP*exp(ETA_CL)` / `V = TVP*exp(ETA_V)`) is also routed to the numerical M-step with an advisory: the closed form shifts a packed theta by one eta mean and pins it, and no single such shift is the joint maximiser. Give each eta its own typical value to get the closed-form update.

#### Where the data read θ or η beside the parameter

The closed-form step holds $\phi = g(\theta) + \eta$ and moves $\theta$. That is the likelihood’s score only if the data read $\theta$ and $\eta$ through $\phi$ alone, under every link. So in everything the data are computed from, each must enter the anchoring term once and nothing else. These lines give up the mu-reference of `V = TVV * exp(ETA_V)`:

- a block outside `[individual_parameters]` reading either (`obs_scale = exp(ETA_V)`, `obs_scale = TVV`, an error or event model);
- a second use in the block (`V = V * exp(0.5 * ETA_V)`, `V = V + 0.1 * TVV`, a second parameter `Q = THQ * exp(0.5 * ETA_V)` that the model reads, or the same within the line);
- a condition on it (`if (ETA_V > 0)`);
- a multi-θ typical value that reads the θ and takes no covariate group step: one a later line overwrites or a branch changes, or one the run declines (negligible variance, a clash with another anchor, a mixture).

These keep it: a use through the parameter itself (`obs_scale = V`, `KE = CL / V`, `if (SEX == 1) { V = V * 1.2 }`), the same term written out again (`scale = TVLAMBDA * exp(ETA_LAMBDA)` in `[event_model]`), and a line the data do not read (`ET2 = ETA_V` for an output column). Such a θ takes the numerical M-step under SAEM, IMP and IMPMAP. Bayes draws it by the random walk with its shift move; its conjugate step still draws the other typical values.

##### The two score steps

Under SAEM such a θ has no sufficient statistic. The maximiser of one draw, or an average of those maximisers, has its fixed point where $\mathrm{E}[\hat\theta(z)] = \theta$, which is not the likelihood’s maximum: it is off by a term of order $1/N$ *divided by the share of the information the data keep* after the random effects. So under `rw` the θ is stepped on the likelihood’s score instead, on every iteration, twice from each draw. With $\eta$ held:

$$\theta_k = \theta_{k-1} + \gamma_k J_{k-1}^{-1} \sum_i s_i(z_k), \qquad
J_k = J_{k-1} + k^{-\alpha}\Big(\sum_i I_i(z_k) - J_{k-1}\Big),$$

(`$\gamma_k$` is the run’s gain, 1 in the exploration.) $s_i$ and $I_i$ are the gradient and the expected information of subject $i$’s data log-likelihood at its draw, and $\alpha$ the run’s step exponent. This first step is Fisher scoring in θ and $\log\sigma$ together, of which θ is kept (σ has its own update): with $J$ in blocks, $J_{\theta\theta} - J_{\theta\sigma}J_{\sigma\sigma}^{-1}J_{\sigma\theta}$ stands for $J$ and $s_\theta - J_{\theta\sigma}J_{\sigma\sigma}^{-1}s_\sigma$ for $s$. With σ held, a proportional error’s information about the scale of the prediction $f$ is mostly what it says about the residual variance, so from a start where $f \ll y$ and σ is large the step is shorter by a factor of order $\sigma^2$ and the fit can stay there: only $f\sigma$ is well determined.

The step is taken in θ itself, also where the optimizer holds $\log\theta$: with $\eta$ held, an additive or multiplicative $\phi$ is linear in θ, while in $\log\theta$ a wanted change $\Delta$ becomes $\theta e^{\Delta/\theta}$, which for a θ near zero is any size. In the exploration this step is halved until the draw’s likelihood does not fall, σ moving by its own part of the joint step: σ is solved with θ held, and from a far start a step that made the fit worse would be taken up by σ, after which both run off. An inverse-logit of the whole line, `inv_logit(TVF + ETA_F)`, is linear in $\theta + \eta$ and no exception. A probability-scale value with the logit taken inside, `inv_logit(logit(TVF) + ETA_F)`, is *not* linear in θ; there the bounds keep θ in $(0, 1)$ and the step is the Fisher scoring step of that scale. And with $\phi$ held, $\mu = g(\theta)$ moving and $\eta$ against it, on the same draw:

$$\mu \mathrel{+}= \gamma_k J_B^{-1} \sum_i \Big(\Omega^{-1}\eta_i + \frac{\partial \log p(y_i)}{\partial \mu}\Big|_{\phi}\Big),
\qquad J_B \approx N\,\Omega^{-1} + \sum_i I_i\big|_{\phi}.$$

By Fisher’s identity both scores have the likelihood’s score as their mean, so the fixed point is the likelihood’s maximum. The first step covers the share $f$ of the information the data keep after the random effects and the second about $1 - f$, so neither a sparse nor a rich data set leaves the start behind slowly; for a linear Gaussian model the two add up to the Newton step. Using a parameter in both coordinates is the interweaving of Yu and Meng (2011)[^1].

The second step is not taken for a θ whose line adds no η of its own to it, or for an η that moves a jump; the first alone then moves such a θ slowly where the data say little about it (raise `n_convergence`). Under `hmc` these θ move with the effects in the joint step. With `score_sa`, IMP, IMPMAP or a θ that moves a jump, the numerical M-step is kept.

What the steps use depends on the likelihood and the population:

|  | $J$ of the steps |
|----|----|
| Gaussian residual (additive, proportional, combined, transformed), with or without IOV | expected information of the data |
| M3, correlated residual, time-to-event, counts, Markov, `[covariate_nn]`, θ-dependent magnitude, FREM | outer products of the subjects’ scores from earlier draws |
| `[mixture]` | as above, everything per class: each subject is scored in its drawn class, with that class’s Ω and mu-reference |

With outer products and fewer subjects than such θ, the first step cannot be formed and those θ wait; the second, whose $J_B$ is at least $N\,\Omega^{-1}$, moves them. Under a mixture the number of subjects in a class changes from draw to draw, so $J$ is averaged per subject and multiplied by the present draw’s number: an emptying class cannot leave behind a long step.

##### Where it can still stop short

From starts several times off on a value that the data read strongly, a fit can still end in the region of large σ: the second step is held by the prior on the random effects, and the first moves the shape of the curve together with its scale. A `[mixture]` with very few subjects (six, say) can end the default 150 + 250 iterations with its classes overlapping and $\Omega$ too large, because a small $\Omega$ is approached slowly and the classes are drawn, not chosen. Compare seeds, and raise `n_exploration` and `n_convergence`.

#### Additive mu-references

An additive typical value, `E0 = TVE0 + ETA_E0`, has $g = \mathrm{id}$, so its mu is the natural $\theta$. A theta with a non-negative lower bound is packed as $\log\theta$, so the packed value is not the mu. Since [\#2540](https://github.com/FeRx-NLME/ferx-core/issues/2540) SAEM shifts the natural value instead, $\theta \leftarrow \theta + \gamma_k\,\overline{\eta}$, clamps it to the bounds, repacks it, and re-centres the etas by the change it actually made. The same update applies to an identity-packed theta. This is single-population SAEM only. Under a `[mixture]` an additive anchor stays on the numerical M-step, since the class-aware shift has no additive arm, and SAEM names it in a warning (`the additive mu-referenced typical value(s) … are estimated by the numerical M-step in this [mixture] model`, [\#2548](https://github.com/FeRx-NLME/ferx-core/issues/2548)). Check such a value against a FOCEI fit, or write the parameter log-normal with a non-negative lower bound, which the class-aware shift covers. A log-normal theta with a negative lower bound is identity-packed and stays on the numerical M-step as well. IMP and IMPMAP step the packed value, so for them an additive theta takes the numerical M-step too, which is why FOCEI is the check.

The typical value can have a line of its own or share one with other terms. Since [\#2544](https://github.com/FeRx-NLME/ferx-core/issues/2544) these two are the same mu-reference:

    E0   = TVE0 + ETA_E0
    BASE = E0 + PLACEBO + KAPPA_ARM

    BASE = TVE0 + PLACEBO + ETA_E0 + KAPPA_ARM

A line is recognised when it adds one bare theta, one eta, and terms that read neither; the terms may read kappas, covariates and other thetas. NONMEM writes the same thing as `MU_1 = THETA(1)` with `E0 = MU_1 + ETA(1)` or `BASE = MU_1 + PLA + ETA(1)`; the two streams end bit-identical (`nonmem_anchor/saem_additive_mu_inline.ctl`). The theta and the eta must enter the model only through that line, in either spelling. When another block reads the theta, or another individual parameter that the model reads does, or another line reads the eta, the anchor is dropped and SAEM warns `not mu-referenced: BASE`: the shift sets the theta to the mean of $\theta + \eta_i$, which is the M-step only if nothing else moves with it. [Individual parameters](../model-file/individual-parameters.llms.md#sec-typical-own-line) lists the shapes that are not recognised.

Without the shift, an additive theta sits on a ridge. With the etas frozen, the data determine only $\theta + \overline{\eta}$. The split between the two is set only by the eta prior, which reaches $\theta$ only through later E-steps, and the offset in $\overline{\eta}$ is added to $\omega^2$. On `tests/data/mbma_placebo`, where the FOCEI objective is the exact likelihood (minimum 97.0700), SAEM stopped 1–11 OFV units above the minimum on five seeds, with TVE0 4.7 low and $\omega^2$ 30.3 against 4.81. NONMEM SAEM without `MU_` does the same. With only TVE0 and $\omega^2$ free (`nonmem_anchor/saem_additive_mu.ferx`), measured on five seeds:

|  | OFV (MLE 165.8260) |
|----|----|
| ferx, `BASE = TVE0 + PLAFIX + ETA_E0` before \#2544, or with TVE0 read elsewhere | 168.54 – 172.76 |
| NONMEM, no `MU_` | 167.41 – 174.32 |
| ferx, `E0 = TVE0 + ETA_E0`, and `BASE = TVE0 + PLAFIX + ETA_E0` since \#2544 | 165.8260 – 165.8266 |
| NONMEM, `MU_1` | 165.8260 – 165.8261 |

On the full `mbma_placebo` model with the split spelling, SAEM lands at 97.33–98.39. The rest of the gap comes from the 21 thetas still on the numerical M-step ([\#2470](https://github.com/FeRx-NLME/ferx-core/issues/2470)). For a model that is linear in its etas, as this one is, FOCEI is the exact likelihood and the better estimator to report.

NLopt still runs for any remaining thetas (non-mu-referenced); the closed-form-updated thetas are pinned at their new values for the NLopt call.

#### Covariate mu-references: typical values that read several thetas

A typical value that reads **two or more** thetas has no single anchor:

    CL = (TVCL + (CRCL - 90) * TH_CRCL) * exp(ETA_CL)   # additive covariate
    CL = TVCL * (WT / 70) ^ TH_WT * exp(ETA_CL)           # estimated exponent
    F  = inv_logit(LOGIT_F + TH_SEX * SEX + ETA_F)        # logit-scale covariate

Before [\#619](https://github.com/FeRx-NLME/ferx-core/issues/619) every theta in such a value sat on the numerical M-step, which holds each subject’s sampled η fixed. That is the wrong coordinate system for a covariate slope: once the MH sampler has let η absorb the covariate-correlated part of the between-subject variation, the slope sees almost no gradient, and the two drift together — on the fluconazole model of \#619 the renal gradient reached its bound at 0.

ferx now records such a value as a **covariate mu-reference** (all its thetas, one eta) and gives it the mu-referencing M-step in its general form. Holding each subject’s $\phi_i = g(A_i(\theta)) + \eta_i$ fixed, the group’s thetas are re-fitted to the population of individual values:

$$\hat\theta = \arg\min_\theta \; \sum_i \tfrac12\,(\phi_i - g(A_i(\theta)))^\top \Omega^{-1} (\phi_i - g(A_i(\theta))) \;+\; \sum_i -\log p(y_i \mid \phi_i, \theta)$$

with $A_i$ the eta-free typical value at subject $i$’s covariates and $g$ the link (`log` or the logit-scale identity). The data term drops out — and the step is an exact nonlinear least-squares fit (Gauss–Newton) — when three things hold: every covariate the value reads is **constant within each subject**, no estimated theta of the group is read **anywhere else in the model**, and no *other* individual parameter reads the group’s **eta**. Otherwise the term stays live and the sum is minimised numerically (BOBYQA), still in the $\phi$-frozen coordinates. A covariate that **varies within a subject** leaves a $\theta$-dependence through the within-subject ratio $A_i(t)/A_i(t_0)$; a theta the model reuses — `CL = (TVCL + TH_X*WT) * exp(ETA_CL)` alongside `V = TVV + TH_X` — leaves one through that other parameter, since preserving $\phi_{CL}$ pins `CL` but not `V`; an eta the model reuses — the same `CL` alongside `V = TVV * exp(0.5*ETA_CL)` — leaves one through the re-centring, which holds $\phi_{CL}$ fixed but moves `V`. ferx detects both kinds of reuse and says so in a fit warning naming the theta or the eta. The new estimate is blended with the same SA step $\gamma_k$ as the single-anchor shift, and each η is re-centred by the change in its own mu so $\phi_i$ is unchanged. This is NONMEM’s `MU_1 = LOG(THETA(1) + (CRCL-90)*THETA(2))` — a MU that is nonlinear in THETA — done automatically.

Where $g(A_i(\theta))$ is $c_i + \sum_j (a_{ij}\ln\theta_j + b_{ij}\theta_j)$ — any product of scales, covariate powers and exponentials, `TVCL * (WT/70)^TH_WT * exp(TH_SEX * SEX)` — the coefficients are read off the expression once per subject, and the fit evaluates that row instead of the expression.

**A condition that reads a mu-referenced θ or its η.** The statement `if (THETA_WT > 0.7)` or `if (ETA_CL > 0)` beside such a group is not seen as another reader: the step is taken as if the condition kept its value. The fit is fast, and with a condition on the θ it ends at the right point within a branch. With a condition on the η it can end slightly beside the maximum. A step that takes the condition into account moves very slowly, so it is not used. Prefer a condition on a covariate, or on the individual parameter itself (`if (CL > 5)`), which the step does keep.

##### Typical values that share a theta

Covariate mu-references that **share an estimated theta** are one group ([\#1620](https://github.com/FeRx-NLME/ferx-core/issues/1620)). In `examples/two_cpt_oral_cov.ferx`, `CL` and `V1` both read `THETA_WT`. Stepping them one at a time cannot work: a step over CL’s thetas alone holds $\eta_{V1}$ as drawn — the η-frozen coordinates \#619 removed for a single typical value — so $\phi_{V1}$ absorbs V1’s half of every move of `THETA_WT`, and the exponent drifts to its bound (SAEM put it at 0.0101 against NONMEM’s 0.662). The joint step fits the union of the thetas to every member’s $\phi_i$ under the full $\Omega^{-1}$ form and re-centres every member’s eta. A theta read only by the members is not “read elsewhere”, so such a group still takes the exact engine; one also read outside every group, or by a mu-reference that was itself declined, keeps the data term. A fit warning names the etas and the shared theta. A shared `FIX`ed theta links nothing.

##### A theta that anchors another eta

A covariate mu-reference can also read the theta that **anchors another eta** on its own ([\#1630](https://github.com/FeRx-NLME/ferx-core/issues/1630)) — `V1 = TVV2 * TH_R * (WT/70)^THETA_WT_V1 * exp(ETA_V1)` next to `V2 = TVV2 * exp(ETA_V2)`. Two channels moving `TVV2` in one iteration would have no joint optimum, and declining the group (as ferx did before \#1630) left its covariate exponent on the η-frozen numerical M-step, where it wandered (`THETA_WT_V1` 0.68 / 1.07 / 0.63 over three seeds against FOCEI’s 0.577). Instead the anchor joins the group as a one-theta member: its closed-form shift is dropped, and the joint step fits `TVV2` to both etas’ $\phi_i$ and re-centres both. When nothing else reads `TVV2`, the exact engine still runs. If that other eta has a covariate mu-reference of its own, its anchor never runs, so there is nothing to collide with: the two groups simply share the theta and merge as above. A group is still declined when the anchor’s eta has an IIV below `1e-3`, or when the anchor’s typical value is not on a log or logit scale (`TVV2 + ETA_V2`), and the warning says which.

##### Scope, and when a group is declined

A covariate mu-reference is used by SAEM and IMP/IMPMAP only; `mu_refs` (inner-loop centring, `suggest_start`, reporting) is unchanged, so FOCE/FOCEI/Laplace fits are byte-identical with and without one. It is declined — with a warning naming the thetas, which are then estimated as if it were absent — when the eta’s initial IIV is below `1e-3`, when every theta of the group is `FIX`ed, under a mixture model, and under `mu_referencing = false`. A group step also stands down for one iteration when the typical value is not finite for some subject at the current θ — an additive form such as `TVCL + (CRCL-90)*TH_CRCL` can go ≤ 0 for a low-covariate subject — and the fit reports how many iterations that happened on, since the thetas were then moved by the numerical M-step (or, under IMP/IMPMAP, left to it) rather than by the group. A value that reads `TIME`, `MIXNUM`, a second eta, or a local variable that an `if` assigns in only some of its arms (or from a theta) is not recorded at all; a covariate local every arm of an `if` / `else` assigns, and a `min` / `max` of one, are seen through ([\#1422](https://github.com/FeRx-NLME/ferx-core/issues/1422)).

#### Scalar residual-error update

For a single, free additive or proportional residual SD in a single-population, uncensored Gaussian model in which every free structural theta takes the [single-anchor closed-form shift](#saem-mstep-closed-form) (one theta anchoring one eta, on the log, logit or [additive](#saem-mstep-additive) scale the table allows), SAEM also averages the residual sufficient statistic instead of replacing the SD with the latest MCMC draw’s conditional optimum. For additive error it stores

$$S_r \leftarrow (1-\gamma_k)S_r + \gamma_k\sum_{ij}(y_{ij}-f_{ij})^2,
\qquad \sigma = \sqrt{S_r/n_{\mathrm{obs}}}.$$

For proportional error, the summand is divided by $f_{ij}^2$. This reduces otherwise persistent final-draw Monte Carlo noise in the residual SD. It is an internal exact M-step for that restricted likelihood, not a new fit option. Combined or multi-endpoint error, `block_sigma`, M3 censoring, IOV, `iiv_on_ruv`, FREM, custom residual magnitude, log-transform-both-sides, mixtures, fixed residual SDs, models with a free numerical structural theta, and models with a [covariate mu-reference](#saem-mstep-covariate-mu-ref) continue to use the general NLopt M-step: the group’s eta leaves the single-anchor pairs, so its free anchor typical value takes no single-anchor shift. That holds even when the exponent is `FIX`ed, since a fixed theta still makes the value read two thetas (measured on `two_cpt_oral_cov` with `THETA_WT` and `THETA_CRCL` fixed); a literal exponent (`(WT/70)^0.75`) keeps it a single anchor and the closed form applies.

#### The NLopt M-step (BOBYQA)

The NLopt M-step uses **BOBYQA** (derivative-free trust-region with quadratic interpolation). The earlier gradient-based SLSQP path was found to lock onto one side of the Emax-Hill identifiability ridge on the dense-Emax PKPD benchmark (under-estimating EMAX by ~40% at virtually identical OFV); BOBYQA’s quadratic trust-region exploration lands much closer to truth and ~40% faster on that benchmark (no FD-gradient eval per parameter), while remaining numerically equivalent (ΔOFV \< 0.1) on simpler PK-only models.

When `mu_referencing = false`, the full NLopt M-step runs for all thetas as before.

#### The optimizer of the numerical M-step (`mstep_optimizer`)

##### The two solves

The numerical θ/σ M-step minimises a sum of per-observation Gaussian negative log-likelihoods at the iteration’s frozen η (SAEM) or at importance-weighted samples (IMP, IMPMAP). `mstep_optimizer = auto`, the default, runs `newton` wherever its scope (below) holds and `bobyqa` elsewhere. With no θ left to the numerical solve (every θ is owned by a closed-form step) its steps are arithmetic on one set of predictions. It is a rule, not a request the model can fail, so it is silent; the fit file records the result (`mstep_optimizer: newton` under `model`) and `FitResult::mstep_optimizer_used` carries it (both are absent where SAEM runs no numerical solve at all: where the [scalar residual-error update](#scalar-residual-error-update) moves the only σ and every free θ is owned by a closed-form step. A model with a [covariate mu-reference](#saem-mstep-covariate-mu-ref) does not qualify for that update; when every other free θ is owned by a closed-form step (a single-anchor shift or a covariate group’s step, the group’s own θ included) the solve is σ-only. `auto` records `newton` where `newton` is in scope, with or without a free θ. When `mstep_solver = score_sa` runs, nothing is recorded. [\#3321](https://github.com/FeRx-NLME/ferx-core/issues/3321)). BOBYQA reads only objective *values*: it spends `2n + 1` of them on its first interpolation model and several more per step. The same fit can instead read the exact derivatives, which the adjoint produces from one recording of the predictions:

- `mstep_optimizer = newton` takes Fisher-scoring (Gauss-Newton) steps. One pass returns the objective, its exact score (the adjoint θ score and the analytic σ score) and the expected information `Σⱼ [∇fⱼ∇fⱼᵀ/Vⱼ + ½ ∇Vⱼ∇Vⱼᵀ/Vⱼ²]`, which is positive semi-definite. The step solves it from the previous M-step’s point, Levenberg-damped where it does not factor or the objective rejects it, and a trial point is judged on the objective *value alone*: only an accepted point the solve continues from pays for the derivatives. It stops, as BOBYQA does, on NLopt’s rule: a decrease below `1e-7` relative to the objective’s size (the mean of the old and new values) or below `1e-7` absolute, so an objective near zero, or crossing it, does not collapse the tolerance to nothing — on an accepted plain Fisher step, and at any point on the decrease the *undamped* Fisher step predicts for it (a damping carried over from earlier rejections shortens a step, so a step at that damping understates what is left and never decides convergence) — within the evaluation budget BOBYQA gets (below), in which every pass, value or fused, counts as one evaluation. A warm-started M-step is typically one fused pass plus one or two value passes. The prediction alone never ends a solve before the objective has confirmed a step: a start the model calls converged still takes its one undamped Fisher step (one value pass) and the objective decides, as BOBYQA’s first design always evaluates. Where the objective is dominated by a constant the model cannot see — a start at which a subject is scored by the invalid-variance guard carries 1e13 of it — the relative tolerance is the constant’s, and a decrease of 0.08 predicted there is far inside it while the smooth part still has something to give. A start that is converged costs one value pass for it; measured over nine Newton fits (SAEM, IMP, IMPMAP; three seeds each) the confirmation changes whole-fit instructions by 0.97 to 1.00 times (SAEM 0.99 to 1.00, IMP and IMPMAP 0.97 to 0.99): it does not slow a fit.
- `mstep_optimizer = lbfgs` runs NLopt L-BFGS on the same score. It needs a gradient pass per iteration and has no curvature to start from (see the table); it is kept as the quasi-Newton alternative.

All three solve the same problem — same objective, packed space, bounds and tolerance — so they move to the same optimum; they are not a different estimator. An explicit `newton` on a model outside its scope still warns and runs `bobyqa`; `auto` does not.

##### θ-free residual magnitudes

Newton’s scope includes a residual magnitude that reads no θ (#3064): `weight = SE`, the MBMA weighting, reads no θ, so θ reaches the residual variance only through the prediction and the expected information keeps its closed form (checked against the observed Hessian on paired residuals). Before, every magnitude was excluded, and since BOBYQA runs to tolerance an SE-weighted MBMA fit paid for it in full. Measured on macOS arm64, SAEM fit time (median) and importance-sampled −2 log L (`saem_ofv = imp`, mean over seeds), `auto` (now Newton) against `bobyqa`:

| Model | Seeds | `auto` | `bobyqa` | −2 log L, `auto` | −2 log L, `bobyqa` |
|----|----|----|----|----|----|
| `mbma_placebo` (ferx-r example, `weight = SE`, 22 θ, arm κ) | 5 | 0.17 s | 7.2 s | 98.01 | 98.34 |
| naproxen MBMA in the `weight = WPSE` form (7 θ) | 25 | 0.10 s | 0.45 s | −172.00 | −172.05 |

Paired by seed, `auto` − `bobyqa` is −0.32 (standard error 0.35) on `mbma_placebo` and 0.05 (standard error 0.23) on naproxen: the same objective within seed noise. A magnitude that reads a θ, such as `σ·(1 + THETA·X)`, moves the variance directly and stays outside the scope.

##### Budget and scope

BOBYQA runs to its tolerance (`1e-7` relative) wherever it runs: `bobyqa` itself, the out-of-scope models under `auto`, and Newton’s continuation. Its evaluation budget is a runaway guard of 100 evaluations per interpolation point of its model (`2n + 1` points for `n` free coordinates), not the `mstep_maxiter · (n + 1)` of a gradient method, which BOBYQA’s own first design (`2n + 1` evaluations) used up: with nine numerical θ nearly every M-step stopped on that budget, far from the maximiser. The 100 is not tuned: it is 3 times the largest need measured, and the stop-reason census below shows the guard binding on none of the benchmark M-steps. `lbfgs` (a gradient method, `n + 1` evaluations per gradient) and SAEM’s mixture arm (which keeps its pre-#1415 configuration) keep `maxiter · (n + 1)`.

`newton` serves exactly the models whose expected information has a closed form from the adjoint: the adjoint in scope, a plain Gaussian likelihood (no M3 censoring, TTE endpoint, `block_sigma` residual correlation, `[covariate_nn]` θ or residual magnitude that reads a θ), and not a mixture (SAEM, IMP and IMPMAP alike). IOV is inside it. This is decided once per fit; on any other model the M-step runs `bobyqa`, and a warning in the fit’s `warnings` names the property that put the model out of scope. Fisher scoring is never run on finite-difference curvature. A Newton solve that cannot take a step it has not converged for (information that does not factor at any damping, or no damped step that decreases the objective) continues with BOBYQA from the point it reached, with the evaluations Newton did not spend (one budget per M-step), and the weighted M-step’s failure and frozen-coordinate gates (`W_MCEM_MSTEP_FAILED`, `W_MCEM_MSTEP_FROZEN`) see that continuation. So does a solve whose information is unavailable at run time — a subject whose recording the adjoint declines inside a model the scope decision admitted: the fit’s `warnings` count the M-steps handed to BOBYQA this way and the cause.

##### Measured

Whole SAEM fits (150 + 250 iterations, `--threads 1`, instructions retired in user space, median of five seeds). Every optimizer first benefits from the prediction memo described next; the “before” column is the default solve without it.

| set | numerical M-step | BOBYQA before | BOBYQA | L-BFGS | Newton |
|----|----|----|----|----|----|
| `pk1` (500 subjects) | σ only | 26.79 G | **20.19** (1.33×) | 23.15 | 20.38 |
| `pk1_ode` | σ only | 78.95 | **40.37** (1.96×) | 43.32 | 40.52 |
| `pk1_sparse` | σ only | 10.72 | **8.20** (1.31×) | 9.13 | 8.54 |
| `pk2_big` (14 θ) | σ and 2 θ | 40.16 | **28.24** (1.42×) | 32.04 | 28.75 |
| `wiov` (IOV) | σ only | 82.37 | **60.31** (1.37×) | 64.49 | 61.13 |
| `corr` | none (all closed form) | 8.04 | 8.04 | 8.04 | 8.04 |

Without the memo (the first measurement of this option) Newton was 1.13 to 1.54 times cheaper than BOBYQA, because BOBYQA’s 8 to 15 value evaluations each predicted again and Newton needs 3 to 4 passes. Predictions never depend on σ and a solve holds every η, κ and importance sample fixed, so every evaluation at an unchanged θ shares one prediction pass per subject (per sample): in a σ-only M-step that is every evaluation. The memo is kept only where an evaluation can repeat a θ — a SAEM solve whose θ are all pinned (every evaluation) and a Newton solve (the value pass at a trial point, then the fused pass at the accepted one); a free-θ solve under BOBYQA or L-BFGS visits no θ twice and stores nothing. IMP and IMPMAP keep it under `newton` and `lbfgs` only: their samples are `imp_samples` (1000 by default, up to 10 000 under auto-sampling) per subject, so the memo is `subjects × samples × n_obs` numbers, several times what the estimator itself holds, and a default fit must not grow by that. (Under `bobyqa` it would serve the σ-only solve on every evaluation and halve a fit’s instructions, 2.1× on the benchmarks, for 112 MB at 2000 subjects × 1000 samples × 7 observations; under the opt-in solvers the cost is the documented price of the option.) A sample takes space only once it is scored (a zero importance weight takes none), and a subject’s buffer grows with the samples scored, never with the sample count. A Newton solve that stalls and hands over to BOBYQA drops a memo that follows θ (free θ) first: BOBYQA evaluates each θ once, so that memo could only copy predictions in and never serve one. A memo that holds a pinned θ (a σ-only solve) is kept: the continuation sees the same θ bit for bit and every one of its evaluations is a hit. The θ is compared once per evaluation and a subject’s samples share one buffer that a hit borrows. It returns the predictions the solve’s own predictor returned the first time, so the fit file and the sdtab of all 90 fits (6 sets, 3 optimizers, 5 seeds) are byte-identical to the memo-free run, and BOBYQA alone takes 1.3 to 2.0 times fewer instructions. What is left of a σ-only M-step is that pass plus residual arithmetic, and Newton does the arithmetic on rows prepared once, in 3 to 4 passes against BOBYQA’s 8 to 15.

Same-seed estimates agree with BOBYQA’s to well inside one standard error on every parameter of `pk1`, `pk1_ode` and `wiov` (largest median difference 0.21 SE, largest single seed 0.37 SE). `pk1_sparse` moves a typical value by up to 1.5 SE on one seed, with an importance-sampled −2 log L within seed noise (BOBYQA 1415.0, Newton 1414.9 median). On `pk2_big`, the 14-θ model whose SAEM fits spread widely from seed to seed, 15 seeds give an importance-sampled −2 log L of −3501.9 (median) under both BOBYQA and Newton, means −3501.0 and −3499.7 (standard deviations 4.3 and 5.8): not distinguishable at this sample size, with Newton’s bad tail a little heavier (its worst seed is 13 units worse than BOBYQA’s fit of the same seed).

Against NONMEM and the published references, the anchors that run a numerical M-step (`warfarin_impmap`, `warfarin_imp`, `warfarin_iov_impmap`, `covmuref_power_saem`) land on the same worst \|z\| under every optimizer to the six digits the fit file prints: with σ the only numerical coordinate the solve is one-dimensional and every optimizer converges to the same point, so identical anchor rows are the expected reading, not a sign that the option did nothing (`mstep_optimizer` reaches the M-step on each of the three estimators, the IOV score included; a unit test counts the solver that actually ran).

##### Newton as the default

`mstep_optimizer = auto` (#3001) makes Newton the default M-step and BOBYQA run to its tolerance the rule everywhere else. This changes default results. Measured against the previous default (`bobyqa` on a `maxiter · (n + 1)` budget): seeds 1 and 2, `--threads 1`, instructions retired in user space, importance-sampled −2 log L (`K = 20000`) at the final estimates, so a negative difference is a better fit.

| model | numerical coordinates | instructions, new / old | −2 log L, new − old |
|----|----|----|----|
| `pk2_big_nomu` (SAEM) | 11 | 0.69 | −133.5, −128.6 |
| `warfarin_nomu` | 4 θ + σ | 0.75 | −25.0, −15.9 |
| `mm` (ODE) | 2 | 0.66 | −28.9, −21.4 |
| `anchor_a_nomu` | 9 | 0.51 | −2.4, −23.9 |
| `shared_nomu` | 8 | 0.57 | −5.0, −6.2 |
| `pk1_nomu` (5 seeds) | 5 | 0.68 | −1.5 to +2.9 |
| `imp_non_mu_ref` (IMP) | 14 θ | 0.23 | −1.5, −2.6 |
| IMPMAP, σ only (3 models) | 1 | 0.39 to 0.54 | 0.000 |
| SAEM, σ only, `rw` (8 models, 20 seeds) | 1 to 2 | 0.97 to 1.00 | none beyond the noise |
| SAEM, σ only, `hmc` (13 models, 20 seeds) | 1 to 2 | 0.67 to 0.93 | within ±0.05 |
| SAEM, 2 θ on an ODE model (`frac_ode`) | 3 | 1.14 | within ±1.3 |

The gain on the multi-θ models is mostly BOBYQA’s old budget, not Newton: BOBYQA spends `2n + 1` evaluations on its first design, so on nine numerical θ nearly every M-step stopped on the budget far from the maximiser. Run to its tolerance (explicit `bobyqa` now) it reaches the same −2 log L (−3501 against Newton’s −3502 on a nine-θ model); Newton gets there in 0.5 to 0.7 times the instructions. IMP and IMPMAP gain most on σ-only solves, where BOBYQA has no memo (0.39 to 0.54 times). A model with a numerical θ stays on `newton`: `frac_ode`, an ODE model with two θ that have no η, costs 1.14 times BOBYQA’s instructions there.

Newton’s M-step is as exact as BOBYQA’s at the same tolerance. On `pk1_nomu`, `pk2_big`, `warfarin_iov` and `wiov` (304 M-steps each) a converged reference solve from the same start puts Newton’s objective within 3.4e-4 of it at the worst M-step (median 4e-9 to 9e-6), against 0.14 for BOBYQA at its worst on `pk1_nomu`; in a one-coordinate σ solve BOBYQA is the tighter (median 1e-14 to 3e-12 against 4e-9 to 7e-7) and both are far inside the E-step’s Monte Carlo noise. The census of BOBYQA’s stop reasons over the same fits finds `FtolReached` on every M-step of every model but the mixture arm, at most 33 evaluations per interpolation point, so the 100 of the runaway guard never binds.

The standing seed-to-seed spread decides what a paired difference means. Over 15 seeds `warfarin_iov` gives −2 log L 310.75 (Newton), 310.72 (BOBYQA to tolerance) and 310.56 (previous default), standard deviation 0.5; the worst \|z\| of an ω against NONMEM is 8.1, 6.9 and 5.7 (the ω have a small NONMEM standard error, so the SAEM’s own noise reads as several z). `pk2_big` over 40 seeds gives −3489.4 (Newton, sd 14.7, median −3495.3) and −3488.5 (BOBYQA, sd 11.3, median −3491.9), a paired difference of −0.9 ± 2.0: the same distribution, with two Newton seeds beyond −3460 (−3443.9, −3448.3) against one for BOBYQA (−3459.3). Nothing in the solve separates them. In the worst seed every one of the 304 Newton M-steps converged (none stalled, handed over to BOBYQA, or converged at its start), and each agrees with BOBYQA’s solve from the same state to 1e-4 in log σ; the two fits decorrelate by M-step 10 to 20 from that difference through the E-step’s sampling, and end on different draws from one multimodal SAEM distribution. This model’s numerical M-step is σ only (two σ), so `auto` runs `bobyqa` on it and the default does not see the tail at all.

NONMEM anchors that run a numerical M-step, worst \|z\| before to after (median of two seeds): `warfarin_saem` SAEM 0.73 to 0.73 and IMPMAP 0.74 to 0.74, `warfarin_iov` IMPMAP 0.70 to 0.70, `imp_non_mu_ref` IMP 2.15 to 0.30, `warfarin_nomu` SAEM 17.4 to 4.2.

#### Thetas the closed-form update cannot reach

Two model shapes leave a theta on the numerical M-step. The first is slower; the second can bias the estimate outright.

> **WARNING:**
>
> Whenever the estimation chain runs SAEM, ferx warns if any individual parameter’s random effect is **not** mu-referenced — for example `BASE = TVE0 + PLACEBO + ETA_E0` when TVE0 is also read in `[structural_model]`, so it does not enter only through that line ([additive mu-references](#saem-mstep-additive)). Such parameters cannot use the closed-form EM update above and fall back to the slower NLopt M-step, which can strongly slow convergence. (A typical value that reads several thetas, such as an additive covariate model, is *not* in this class since \#619 — see [covariate mu-references](#saem-mstep-covariate-mu-ref).) The warning fires independently of the `mu_referencing` fit option: turning the option off does not remove the risk — it removes the mu-centering that mitigates it — so the diagnostic is most warranted in exactly that case. Prefer log-mu-referenced forms (`P = TV * exp(ETA)`), the additive form (`E0 = TVE0 + ETA_E0`, or a sum with one bare theta and one eta), or, for a parameter bounded to $(0,1)$, the logit-scale form `P = inv_logit(LOGIT_P + ETA_P)`.

> **IMPORTANT:**
>
> The warning above covers a parameter whose eta ferx could not mu-reference. A **fixed-effect-only theta** — one that carries no eta anywhere in `[individual_parameters]` — is a distinct case, and SAEM warns about it separately:
>
>     SAEM: estimated parameter(s) [TVFRD1] have NO associated ETA, so they are not
>     mu-referenced and are moved only by the η-frozen numerical M-step. ...
>
> Such a theta never receives the closed-form `log θ += γ·mean(η)` shift, which is an exact Robbins-Monro average. Its only channel is the numerical M-step, which re-maximises the conditional observation likelihood against each iteration’s MCMC η draw and assigns the maximiser. That is a valid stochastic-EM update — its fixed point is the marginal optimum whenever the E-step samples the right conditional — but it is noisier than the closed-form shift, it runs only every third exploration iteration, and on a poorly mixing chain it can settle away from the marginal optimum (see the FREM case below).
>
> Before 0.4.x (#1415) this channel was broken in a way that read as “biased”: the NLopt solve behind it started from a first design a quarter of the bound range wide (×12–×26 of the current value on the default bounds) and stopped on a `1e-4` relative tolerance, so it returned a few percent of a step; and \#1011 had then blended even that at 3 % per exploration M-step. The result was a theta that travelled a small fraction of the way to the optimum and stopped, on every model with such a theta — allometric and maturation exponents, covariate slopes, inter-compartmental clearances. Both are fixed: the solve starts local and converges, and the exploration cap is off by default (it is kept only for `iiv_on_ruv` models — see the next section).
>
> Measured on the three `ferx-testdata` models of \#1415, importance-sampled −2 log L at the final estimates (lower is better; the IS readout, not the FOCE approximation the fit YAML reports — see below):
>
> | model (no-ETA thetas) | before | after | reference |
> |----|---:|---:|---:|
> | melphalan (`TVQ`, `CL_CRCL`) | 2705.8 | 2684.0 | NONMEM SAEM 2682.4 |
> | clofarabine (`TVQ`, `TVV2`, `THALF`) | 17778.5 | 17764.3 | NONMEM SAEM 17734.6 |
> | thiotepa (nine of eleven thetas) | 6047.8 | 5827.3 | IS at the FOCEI optimum 5823.6 |
>
> On thiotepa every no-ETA theta had ended within a few percent of its initial value; after the fix they land where FOCEI lands. The in-repo anchor is `covmuref_power` with the weight covariate routed through a local assigned before an `if` with no `else` and again in its arm, so the \#619 group detection does not apply and `TH_WT` rides this channel: NONMEM SAEM 0.921, ferx 0.332 before (its 0.3 start) and 0.961 after. (The fixture wrote a plain `if` / `else` until [\#1422](https://github.com/FeRx-NLME/ferx-core/issues/1422) made that form a group; the values it computes are unchanged.)
>
> Two structural remedies remain better than this channel where they apply:
>
> - **Attach an eta** — `P = TVP * exp(ETA_P)` with a small omega (optionally `FIX`). ferx then mu-references it automatically and the exact closed-form update takes over.
> - **Write a covariate model in a form \#619 can see** — a covariate read from the data directly or through a local, including one every arm of an `if` / `else` assigns, rather than one assigned in only some arms — so the slope joins the typical value’s mu-reference group.
>
> Otherwise cross-check against [FOCEI](../estimation/foce.llms.md) or [IMPMAP](../estimation/impmap.llms.md), which do not depend on this channel.

##### A theta whose eta the shift cannot use

The “NO associated ETA” advisory above lists only thetas that appear in no statement with an eta. A theta that *does* share a parameter with an eta in a form the shift cannot use, such as a Box-Cox `CL = TVCL * exp((exp(ETA_CL)^LAMBDA - 1) / LAMBDA)` (`log CL` is not linear in the eta) or a covariate coefficient no group owns, rides the same numerical M-step but gets its own message (#1715): it “carries an ETA, but not as a mu-referenced typical value”. Keep the transform. Cross-check against FOCEI/IMPMAP, or hold it `FIX`. IMP/IMPMAP and FREM conversion split the same way.

### Averaging a maximiser is not maximising the average

The numerical M-step re-maximises the frozen-η objective against **one** draw and then adopts that maximiser. A maximiser is a nonlinear function of the draw, so what the run converges to is `E[θ*(η)]` rather than the `θ` that maximises `E[Q(θ, η)]` — SAEM’s actual target. The difference is a Jensen-type bias that grows with the dispersion of the draws, which is why it gets *worse* when the E-step samples better (#1458).

It is invisible in the trace: the objective is fine, and only a comparison against a long-run reference or a FOCEI fit shows it. Two opt-in alternatives attack it: one **removes** the Jensen term by never forming a maximiser, the other **shrinks** it by averaging more draws into the one it forms. Both are **off by default**, and a fit that sets neither is bit-identical to before.

#### The two alternatives

`mstep_solver = score_sa`  
Solves the score equation `E[∇Q(x, η)] = 0` by stochastic approximation, preconditioned by the SA-averaged expected information (Kuhn & Lavielle 2005):

    I_k = (1 − γ_k)·I_{k−1} + γ_k·I(x_k, η_k)
    x_{k+1} = x_k − γ_k·(I_k + λ·diag I_k)⁻¹·∇Q(x_k, η_k)

A fixed point needs `E[∇Q(x*, η)] = 0`, which is the stationarity condition of the averaged objective, so no Jensen term arises. σ takes the same Newton *direction* as every other coordinate, but the step gives it a **target** that `damp_mstep_sigma_variance` then moves it a `γ_σ = min(γ, 0.2, γ_mstep)` fraction of the way to, on the variance scale — the same [\#1445](https://github.com/FeRx-NLME/ferx-core/issues/1445) policy the derivative-free arms use, not a second copy of it. That is a smaller *gain* on the step, not the blend stacked on top of it (which really would move σ at `γ²`). One gradient sweep is cheaper than the population passes a derivative-free solve run to its tolerance costs (tens to hundreds of value evaluations per M-step), so this M-step runs every iteration rather than every third during exploration. The score’s θ block, and the per-observation `∂f/∂θ` the expected information is built from, are exact: one recording of the subject’s predictions with θ on the adjoint’s tape and one reverse sweep, whatever the number of θ, in place of a forward difference per θ. A model outside the adjoint recorder’s scope keeps the forward difference.

`mstep_draws = K`  
Averages the *derivative-free* M-step objective over this iteration’s η draw and the previous `K − 1` iterations’ draws, so the maximiser NLopt returns is the maximiser of an average. The bias falls roughly as `1/K` — it shrinks, it does not go away — at `K` times the M-step’s objective evaluations, and only to the extent that consecutive draws decorrelate, which under the default sticky random-walk E-step they largely do not. Ignored under `score_sa`.

Both are restricted to the plain Gaussian residual scope the expected information has a closed form on: no IOV, no [mixture](../estimation/mixture.llms.md), no M3, no time-to-event endpoint, no `block_sigma` residual correlation, no `[covariate_nn]` θ, no residual magnitude that reads a θ. A θ-free magnitude (`weight = SE`, the MBMA form) leaves θ reaching the variance only through the prediction and is in scope since \#3064. FREM is in scope since \#1421, which fixed the σ score of its covariate pseudo-observations. A model outside it keeps the historical solver and says so by name in the fit’s warnings.

#### Measured

On the busulfan benchmark of \#1458 (`ferx-testdata/busulfan_dominic`, 600 subjects, analytic 2-cpt IV, `block_omega(ETA_CL, ETA_V1)` + `omega ETA_V2`, combined error, `TVQ` with no ETA), 6 seeds at the default 150/250/20 schedule, on the importance-sampled −2 log L — the neutral readout, since a SAEM fit has no objective of its own. `B6qfix` is the same model with `TVQ` held `FIX`, which removes this channel and nothing else:

|  | `TVQ` free | `TVQ` FIX | what a free no-ETA θ costs |
|----|----|----|----|
| default (`bobyqa`) | 60044.87 ± 3.29 | 60035.12 ± 2.08 | **+9.75** |
| `mstep_solver = score_sa` | 60034.59 ± 5.27 | 60031.22 ± 3.35 | **+3.37** |
| `mstep_draws = 2` | 60043.87 ± 3.77 | 60034.62 ± 3.45 | +9.25 |
| `mstep_draws = 3` | 60045.61 ± 2.36 | 60033.99 ± 3.50 | +11.62 |

`score_sa` removes about two-thirds of the penalty, at the same cost (6.40 against 6.47 CPU-seconds: one gradient sweep every iteration in place of a derivative-free solve every third). `mstep_draws` does not move it at all here and costs 53 % (`K = 2`) to 89 % (`K = 3`) more CPU — consecutive draws of the default random-walk E-step are too correlated for a two- or three-draw average to be worth anything, which is the regime \#1458 predicted it would fail in. It is kept because that argument is about the *kernel*, not about the estimator, and a near-i.i.d. kernel changes it.

On the 100-subject subset the three arms are a tie (7531.37 ± 0.37 default against 7531.14 ± 0.93 for `score_sa`), with `score_sa`’s seed spread 2.5× wider.

#### Why `score_sa` is not the default

It was a candidate in [\#1449](https://github.com/FeRx-NLME/ferx-core/issues/1449) and it is not a close call on either side, which is why the answer is worth recording.

**For.** Re-measured at today’s shipped defaults (`n_mh_steps = auto`) over all eight SAEM benchmarks, 6 seeds each, single-threaded, it is tie-or-better than `bobyqa` on the importance-sampled −2 log L on every one — best on busulfan (−5.14), busulfan-`TVQ`-FIX (−5.58) and the thiotepa ODE bench (−11.07) — and it costs **25–54 % less CPU** (cefepime 5.36 → 2.45 s, thiotepa 215 → 94 s), because one gradient sweep per iteration replaces a derivative-free solve whose cost is the population passes of a BOBYQA solve run to its tolerance (tens to hundreds of value evaluations per M-step).

**Against — the σ half, fixed in [\#1480](https://github.com/FeRx-NLME/ferx-core/issues/1480).** As \#1458 shipped it, `score_sa` stepped σ at the shared γ and in packed (log σ) units, which is \#1445’s two defects at once: during exploration `γ = 1`, so that is a *full* Newton step to one draw’s score root with no Robbins-Monro averaging, and a log-scale blend is a geometric mean of the σ sequence. On the sparse combined-error fixture of \#1445 — 300 subjects with a median of one observation each, truth `combined(prop = 0.13, add = 1.8)` — it scattered the *minority* additive σ. Measured seeds 1 / 2 / 3, `ci-test`, aarch64:

|                                       | `ADD_ERR` (truth 1.8)  | cross-seed sd |
|---------------------------------------|------------------------|---------------|
| `bobyqa` (the default)                | 1.33 / 1.83 / 2.17     | 0.42          |
| `score_sa` as \#1458 shipped it       | **0.84 / 0.52 / 1.13** | 0.31          |
| `score_sa` with the γ_σ schedule only | 0.87 / 0.99 / 1.20     | 0.17          |
| `score_sa` after \#1480               | 1.90 / 1.86 / 2.11     | 0.14          |

The third row is why the fix is both halves: the schedule alone still leaves seed 1 at 0.87, under the factor-of-two gate of 0.9. The objective could not see any of it — the FOCE readout differs by under 2 units across all those fits, and the benchmark suite’s −2 log L prefers `score_sa` throughout. This is the same channel \#1445 is about, a variance component identified only where `σ_add` and `σ_prop·f` are comparable, and it is why `tests/saem_combined_error.rs` scores it against **simulation truth** rather than against another estimator.

**Against — the θ half, still open (#1480).** On the \#619 `covmuref_power` anchor, whose `TH_WT` anchors no mu-reference and therefore moves only through this channel, `score_sa` at the default 150/250 schedule reaches **0.746** against NONMEM SAEM’s 0.921 — outside the 0.12 window the default solver satisfies. It is slow rather than wrong: at 300/700 it lands at **0.9845** (\|Δ\| 0.063) while `bobyqa` at that same schedule *overshoots* to 1.1485 (\|Δ\| 0.227). So the window is a property of the estimator and the schedule together, and `score_sa` needs a longer run on a θ that starts far from its optimum. `tests/saem_covariate_mu_ref.rs` keeps the anchor at 300/700 live and gates the default-schedule arm on the open issue.

A default has to be safe for the parameter the likelihood barely constrains and has to converge in the schedule it ships with, so `score_sa` stays opt-in. It is worth reaching for on a model with a free θ that has no ETA, with a longer schedule than the default if that θ starts far away.

One further thing \#1449 measured: `score_sa`’s score/information sweep does not reuse the cached event schedule, so on a model whose `[individual_parameters]` read `TIME` or a time-varying covariate it rebuilds two schedules per subject per iteration. That is an unrealised saving on top of the CPU numbers above, not a regression against them.

Two things the numbers do **not** say. First, `d_final` against a long-run reference gets *worse* under `score_sa` (`TVQ` moves from −0.04 to −0.18 log units away from it) — but that reference is the same estimator run longer, so it carries the same bias, and it cannot arbitrate a change that removes it. Second, a FOCEI fit of the same model is not the oracle either: its own importance-sampled −2 log L is 60046.43, worse than every SAEM arm above, so it locates `TVQ` (7.60) no better than they do.

> **NOTE:**
>
> A θ that carries a random effect gets the exact closed-form Robbins-Monro shift and never enters this channel at all. Both options above make the numerical channel unbiased in the limit; the closed form is exact at every iteration. Where the model can be written so \#619’s [covariate mu-references](#saem-mstep-covariate-mu-ref) apply, that remains the better fix.

### The exploration cap (`mstep_damping`) is a hold, not a cure

`mstep_damping` blends the numerical M-step result in as `θ ← θ + γ_θ·(θ* − θ)` during exploration, with `γ_θ` capped at the value you set, and averages it at the convergence-phase `γ` after that. **It is off by default** (`1.0`, plain assignment in both phases) for every model except one with `iiv_on_ruv`, which keeps the 0.03 cap — the reason is measured below. With [`hmc`](#saem-hmc) both cap the joint step of a θ without an ETA and the ETAs too.

    [fit_options]
      method        = saem
      mstep_damping = 0.03   # opt in: hold the no-ETA thetas near their start

It was introduced by \#1011 at a default of 0.03 after a FREM `iiv_on_ruv` model (475 subjects, 12 etas) whose absorption-split fraction `TVFRD1` (`D1 = MAT*(1-TVFRD1)`, `KA = 1/(MAT*TVFRD1)`, no eta of its own) drifted from 0.383 to 0.039 under the undamped update, while IMP (0.311), IMPMAP (0.318) and NONMEM IMP (0.394) agree. The capped fit ended at 0.29–0.36, which read as “landing on the marginal optimum”. \#1415 measured what the cap does, with the M-step solver repaired:

- **It holds the theta where it starts.** On the same reprex: 0.383 → 0.361, and from a deliberately wrong 0.2 start, 0.2 → 0.191. Its good answer was the model’s initial estimate, which that auto-generated model had taken from a FOCEI fit.
- **It freezes every other no-ETA theta the same way**, because the cap divides the number of EM steps the exploration phase amounts to (50 M-steps × cap), and a covariate slope confounded with an eta needs all of them. `covmuref_power` `TH_WT` (NONMEM 0.921, start 0.3): cap 0.03 → 0.323, 0.1 → 0.340, 0.3 → 0.403, off → 0.961. Thiotepa (IS −2 log L, optimum 5824): 0.03 → 5928, 0.1 → 5897, 0.3 → 5860, off → 5827.
- **The convergence-phase Robbins-Monro average hurts too.** `γ = 1/(k−k1)` (the convergence step until \#3433) is the right average for a statistic that is stationary around the optimum, but the sequence of η-frozen maximisers is an EM trajectory, so averaging it weights the early, still-crawling iterates most (`TH_WT` 0.637 with the average, 0.961 without).

#### Why the default is keyed to `iiv_on_ruv`

The FREM drift itself is real and is **not** fixed: undamped, that reprex settles near `TVFRD1` 0.15–0.18 from either start on the default schedule, keeps drifting on a 3× longer one (0.03), and 200 MH steps per iteration do not change it — so it is not plain E-step under-mixing. The importance-sampled objective ranks the drifted point worse, by 7–11 units — see [what \#1421 measured](#saem-1421-measured) below, which also shows that the FOCEI objective first used for this ranking is not a reliable one on an `iiv_on_ruv` model.

It needs **both `iiv_on_ruv` and FREM**. The same model with its `iiv_on_ruv` line and `ETA_RUV` omega removed lands undamped at `TVFRD1` 0.414, `TVMAT` 2.680, `TVV` 137.6 — on NONMEM IMP’s 0.394 / 2.680 / 133.8 — where the 0.03 cap leaves it at 0.342 / 2.228 / 147.5. With `iiv_on_ruv` but without the FREM covariate rows, every SAEM variant lands somewhere the objective cannot tell from the optimum. So **the default is keyed to `iiv_on_ruv`**: such a model keeps the 0.03 cap, every other model runs undamped, and a value you set wins either way. It is keyed to `iiv_on_ruv` alone, not to `iiv_on_ruv` *with* FREM, because that one non-FREM measurement cannot tell the cap from the undamped update: `TVFRD1` is barely identified there, so it shows the cap is harmless on that data, not that undamped is safe on a non-FREM `iiv_on_ruv` model whose no-ETA thetas are identified. If yours is such a model, set `mstep_damping = 1.0` and compare the two fits by importance sampling (see [below](#saem-1421-measured)). `FIX` is the honest spelling of the same hold when the value is known.

#### Which fits it damps

The option only acts on the channel it is about: a fit is damped when NLopt is left estimating a theta that is **not mu-referenced**, which is exactly the situation the advisory above warns about. A theta that is `FIX`, that is pinned out by the mu-reference shift, or that is mu-referenceable at all is left on the undamped update, and setting `mstep_damping` on a model where no theta trips the gate warns that it has no effect rather than accepting it silently. **Sigma takes the same step as theta** when the cap applies, because the numerical M-step is a single NLopt problem over `[θ; σ]` and a partial step on one component alone would be inconsistent. Under `mu_referencing = false` a theta written in a mu-referenceable form is not this channel either, so such a fit keeps the undamped update and the option reports no effect.

[Mixture models](../estimation/mixture.llms.md) are excluded outright. A log-mu-referenced `MIXNUM`-switched typical value takes the closed-form shift (without IOV, \#2458), but one without an orbit move (no mu-ref pair, `mu_referencing = false`, or IOV) goes through the same numerical M-step, where its class typical values must *separate* from a common start, and damping that excursion stalls the separation. The mixture arm also keeps the pre-#1415 M-step solver configuration. On the NONMEM-anchored mixture seed sweep it no longer changes the answer (the switched θ there are closed-form), and for the mixtures without an orbit move no configuration has been anchored yet.

#### What \#1421 measured

On the \#1011 reprex (`n_exploration = 1000`, `n_convergence = 1000`, `n_mh_steps = 50`, seed 12345), ranked by the importance-sampled −2 log L at K = 20000 with the covariate etas Rao-Blackwellised (`frem_rao_blackwell`, the default), evaluated at each point with `imp_eval_only`:

| point                                     | `TVFRD1` |  IS −2 log L |
|-------------------------------------------|---------:|-------------:|
| IMPMAP                                    |    0.318 | 6857.1 ± 1.8 |
| SAEM, `mstep_solver = score_sa`, undamped |    0.147 | 6864.4 ± 1.4 |
| the same, 3× schedule (3000 + 2000)       |    0.063 | 6868.2 ± 1.6 |
| IMPMAP with only `TVFRD1` moved to 0.15   |    0.150 | 6867.3 ± 1.6 |

At K = 5000 the undamped `bobyqa` point (0.149) scores 6866.7 ± 1.9 against IMPMAP’s 6856.0 ± 2.6; the order does not change with K. So on the FREM model the drift moves away from the marginal optimum, and keeps moving on a longer schedule. Every mechanism \#1421 suggested was tested and **ruled out**, each by one run that changes it alone:

- **η_RUV re-centring (#904)** — disabled, undamped still lands at 0.183.
- **Ω feedback** — the 11-eta FREM block held `FIX` at IMPMAP’s Ω, undamped `bobyqa` still lands at 0.148 (0.149 with Ω free); `score_sa` at 0.230.
- **σ** — it reaches IMPMAP’s 0.18 by iteration 5 and stays there.
- **The single-draw Jensen bias** — `score_sa`, which has no Jensen term, drifts too (the table above).
- **Declaration order** — `ETA_RUV` declared after the FREM block: 0.080.

The same data without the FREM covariate rows (the PK block of 3 plus `ETA_RUV`, same schedule) shows no defect to fix: `bobyqa` undamped 0.242, `score_sa` 0.401, the 0.03 hold 0.359, and from a 0.2 start 0.229 (hold) and 0.247 (`score_sa`) all score between −2276.8 and −2272.0 (MC SE 1.0–2.5) — `TVFRD1` is barely identified there, and no SAEM variant is distinguishable from another. What remains of \#1421 is therefore the interaction of FREM’s covariate rows with `iiv_on_ruv`, and the hold stays the default for it.

#### The FOCEI objective cannot rank `iiv_on_ruv` fits

\#1415 ranked the reprex’s drifted and held points by the FOCEI objective at each (47 units apart). That objective is not reliable at `ω_RUV ≈ 0.3`. On a covariate-conditional twin of the reprex — the FREM block replaced by the regression of the PK etas on the covariates implied by IMPMAP’s Ω, so the covariates enter as fixed effects and IS needs no Rao-Blackwellisation — the FOCEI objective sits ~440 units from the IS −2 log L at every point, and it carries a slope in `TVFRD1` that the marginal likelihood does not. Moving `TVFRD1` alone at the IMPMAP point:

| `TVFRD1` | FOCEI objective | IS −2 log L (K = 20000) |
|---------:|----------------:|------------------------:|
|     0.18 |         −1950.7 |           −2394.6 ± 1.4 |
|     0.28 |         −1961.4 |           −2396.8 ± 1.2 |
|     0.35 |         −1965.9 |           −2394.1 ± 1.2 |

FOCEI prefers the larger value by 15 units; IS is flat to within its noise. At the fitted points the two disagree on the *sign*: FOCEI puts the `score_sa` fit (0.184) 13.5 units behind IMPMAP’s (0.279), IS puts it 3.2 ± 2.4 ahead. The same holds for a FOCEI *fit*: on the no-FREM model above it estimates `TVFRD1` 0.413 but `ω_RUV` 0.058 against SAEM’s 0.28, and scores 124–129 units worse than every SAEM point on the IS −2 log L (−2148.2 ± 0.2). Rank `iiv_on_ruv` fits by IS, as the next section recommends for SAEM in general.

### Comparing a SAEM fit to FOCEI: read the importance-sampled objective

By default a SAEM fit reports NONMEM’s SAEM objective as `ofv` ([The reported OFV](#saem-reported-ofv)), which cannot be compared with a FOCEI OFV. The FOCE/Laplace value at the final estimates is what `saem_ofv = focei` reports, and until 0.4.x (#1415) a method *chain* such as `method = [saem, imp]` computed it **without** the η–ε interaction, while `method = saem` alone and every FOCEI fit computed it with. On the thiotepa model that is a 175-unit difference at the same estimates, and it was the bulk of the “SAEM is 341 units worse than FOCEI” that \#1415 reported. A chain now keeps the interaction flag unless its final stage is `foce`, as the single-method form always did. When you compare estimators, compare the importance-sampled −2 log L that an `imp_eval_only` stage prints (`IS done. −2 log L = …`) or `FitResult::importance_sampling`, evaluated at each fit’s estimates.

### One seed cannot compare two builds

SAEM is deterministic at a fixed `seed`: the same binary, model and data give the same estimates to the last digit. A different ferx version can still give a different number at that seed, because almost any change on the chain’s path (an extra random draw, a reordered update) sends it down another trajectory. On the public stand-ins built for [\#2602](https://github.com/FeRx-NLME/ferx-core/issues/2602) (450 subjects each: a two-compartment oral closed form with a block Ω, and the same model as a 3-state ODE), `method = [saem, imp]` with `imp_eval_only = true` was run over 40 seeds. The IS −2 log L had a seed-to-seed sd of 1.5 and 3.4–4.1, and a range of 7 and 14–15. The importance-sampling draw alone, with the SAEM seed held fixed, accounts for an sd of only 0.55 and 0.9. Most of the spread is where the chain ends. So a +4 or +7 between two builds at one seed is not evidence of a regression. Between the September build `e4743847` and `e1a05d1a`, the per-seed differences over the 40 seeds averaged −0.05 ± 0.26 and +0.31 ± 0.66 (mean ± SE).

To compare two builds, compare distributions:

``` bash
tools/saem-seed-sweep.sh --model m.ferx --data d.csv \
  --rev e4743847 --rev main --seeds "$(seq -s ' ' 1 10)"
```

The script builds each revision and runs the model once per seed, with `imp_seed = seed + 1000`. It replaces `seed`, its alias `saem_seed` and `imp_seed` in `[fit_options]`. It prints each build’s mean and sd, and the shift against the first build. The shift is the mean of the per-seed differences, with its standard error. Every build runs the same seed pairs, so pairing is the right test. The model must end in an `imp_eval_only` stage. `--fixed-saem-seed` varies only the IS draw, to measure the Monte-Carlo noise floor by itself.

The number of NLopt evaluations saved is stored in `FitResult::saem_mu_ref_m_step_evals_saved`, accumulated across SAEM iterations as `2 × mstep_maxiter × n_mu_ref_pairs` per outer step (one finite-difference probe pair per pinned mu-ref dimension, capped at `mstep_maxiter` NLopt gradient requests). The field is `None` when mu-referencing is off or method ≠ SAEM.

When `n_leapfrog > 0`, `FitResult::saem_n_subjects_hmc` records how many subjects used HMC at least once during the E-step (the remainder used MH fallback). The field is `None` for MH-only runs. The fit YAML also emits `saem_n_subjects_hmc` and `saem_n_subjects_mh` when the field is `Some`.

### 5. Adaptive Step Sizes

The per-subject step scales $\delta_i$ (MH) and leapfrog step sizes (HMC) are adapted toward a target acceptance rate. Which rule does the adapting is set by `[fit_options] scale_adaptation`.

Target acceptance rates: 40% for the primary block kernel (MH or HMC’s own 65% when `n_leapfrog > 0`), 44% for the componentwise kernel. The block kernel and the componentwise kernel carry independent per-subject scales, and each η’s componentwise scale is adapted separately.

#### `scale_adaptation = interval`

Every `adapt_interval` iterations, from that window’s acceptance rate:

- above target: increase $\delta_i$ by 10% (up to 5.0)
- at or below target: decrease $\delta_i$ by 10% (down to 0.01, or 1e-6 for a componentwise scale)

**Know its reach.** The factor is fixed, so the total movement available is `1.1^n` up or `0.9^n` down over the `n` times the rule fires — and on the default 150 + 250 = 400 iterations at `adapt_interval = 50` that is **8** times, i.e. at most ≈2.1× up or ≈0.43× down *however far from target the chain is*. A model whose optimal step is an order of magnitude below the 0.3 starting value never reaches it. `examples/warfarin_saem.ferx` is such a model: on the default settings its combined acceptance collapses to 1.6% by iteration 26 and sits at 2–4% for the remaining ~375 iterations against the 40% target (issue \#1444).

#### `scale_adaptation = robbins_monro` (default)

A Robbins–Monro step taken **every** iteration, from that iteration’s own rate:

$$\log \delta_i \leftarrow \log \delta_i + c \, k^{-0.6} \, (\hat{a}_k - a^\ast)$$

with $c = 1$, $k$ the 1-based iteration, $\hat{a}_k$ the realised rate and $a^\ast$ the target. The correction is proportional to the discrepancy, so the reach is unlimited, and the $k^{-0.6}$ decay is the diminishing-adaptation condition that keeps an adapting chain valid (Roberts & Rosenthal 2007). The clamps are the same as the interval rule’s.

**It is the default since \#1449, and it was not always a free win.** What ferx measures directly is the acceptance rate, and on `examples/warfarin_saem.ferx` at its shipped settings (150 + 250 iterations, `n_mh_steps = 20`, seed 12345) the combined rate over the last 100 iterations goes from **3.90%** under `interval` to **42.05%** under `robbins_monro`, against the 40% target. That much is reproduced by `tests/saem_scale_adaptation.rs`.

Whether a rate at target makes the *estimates* better is a separate question, and one this page does not answer from its own runs. The SAEM benchmarking in [issue \#1444](https://github.com/FeRx-NLME/ferx-core/issues/1444) reported, over 6 seeds on real datasets, that Robbins–Monro roughly halves warfarin’s final-estimate error against a long-run reference, changes little on models whose baseline scale is already near target, and **regressed** pembrolizumab (303 subjects, 4 η) — a model whose acceptance was already *above* target — by +4.7 on the importance-sampled −2 log L. That regression is what kept the rule opt-in.

It is gone at today’s defaults, and the reason is worth knowing: those measurements were taken at a fixed `n_mh_steps = 20`, and \#1468 made the proposal count `auto`, which resolves to **6** on that model. Re-measured at the shipped defaults over 6 seeds ([\#1449](https://github.com/FeRx-NLME/ferx-core/issues/1449)), Robbins–Monro *improves* pembrolizumab by **−4.7**, and the only bench it costs anything on is vancomycin (+0.98 against a 0.94 cross-seed sd) — which the dead band below removes. \#1444’s own data already pointed this way: at `n_mh_steps = 8` it won on that bench too. These numbers have no NONMEM counterpart (NONMEM’s SAEM exposes no comparable step-scale knob).

`scale_adaptation = interval` restores the historical rule exactly.

The κ (IOV) scales stay on the interval rule under both settings: the per-occasion kernel makes one proposal per occasion per iteration, so a single iteration’s rate for one subject is a ratio of small integers, and the Robbins–Monro arm has not been measured there.

#### `scale_deadband` — only correct a chain that is off target

`[fit_options] scale_deadband = <lo>,<hi>`, **default `0.15,0.60`**, makes the Robbins–Monro step conditional: it fires only when that iteration’s acceptance is **outside** `[lo, hi]`, and inside the band the scale is left bit-for-bit alone (there is no interval bump underneath it — the interval rule is off for the whole run under `robbins_monro`). The band is one absolute acceptance window shared by the block kernel (target 40%) and each componentwise coordinate (44%). It is ignored under `scale_adaptation = interval`, which has no per-iteration step to skip.

It exists for the failure the previous section names: the models Robbins–Monro was written for sit at 2–4%, and the one it regressed was already *above* target and got pulled down onto it.

**What it does, measured, is not quite what it was built for.** Over the 8-benchmark, 6-seed suite of \#1449 the band turns the unbanded rule’s one loss into a win (vancomycin +0.98 → −0.13 on the importance-sampled −2 log L, against a 0.94 cross-seed sd) and keeps most of its gains (pembrolizumab −4.69 → −3.74, warfarin’s rescue intact: tail acceptance 0.041 under `interval`, 0.422 unbanded, 0.391 banded). But it does **not** leave a near-target chain alone: the realised tail acceptance is *lower* under the band than without it on every bench measured, because of the fixed-point shift described below. The improvement is real; the mechanism is not “the controller declined to act”.

Two things to know before setting one:

- **A wide band freezes the scales; it does not disable the dead band.** The rule fires only outside the band, so a band wider than the spread of the per-iteration rate means no step ever runs. `scale_deadband = none` (or an empty band, `lo == hi`) is the spelling that restores plain Robbins–Monro, and a band covering all of `[0, 1]` is rejected with that message rather than accepted.

- **Setting it from Rust is validated too.** `FitOptions::saem_scale_deadband` is public, so a band can reach the sampler without passing the model-file parser. An empty, reversed, out-of-range or everything-covering band is dropped there — the fit runs the unbanded Robbins-Monro rule and says so in its warnings — so the two front ends cannot produce different numerical behaviour for the same option, and neither can freeze the step scales.

- **A band moves the fixed point.** A per-iteration rate is `n_accepted / n_proposals`, so it is quantised to multiples of `1/n_mh_steps` (block) or `1/n_cw_sweeps` (componentwise), and the band censors the small deviations while keeping the tails. Unless the band is symmetric about the target *and* the rate’s distribution is symmetric, the surviving steps do not cancel at the target: the scale settles where the censored deviations balance, which is not where the unbanded rule settles. With the shipped band and `n_mh_steps = 6` that equilibrium is near 33% rather than 40%.

#### Acceptance-rate diagnostics

Two warnings land in `FitResult.warnings` (never on stderr), most severe first:

- **Not mixing** — the cumulative post-burn-in acceptance is below 1%. The sampled ETAs barely moved, so the M-step ran on degenerate sufficient statistics and Ω/σ are unreliable. The realised tail rate is also available as `FitResult::saem_mh_accept_tail`, so a script can check mixing without matching on the warning text.

- **Persistently far from target** — the acceptance over the **last 100** post-burn-in iterations is outside 10–80%. The band is deliberately wide: a fit at 0.25 or 0.60 is unremarkable, and this is not a range of “good” rates but the range outside which the step scales have demonstrably failed to find their target. The message carries the realised tail rate, the target, the window length and the cumulative rate, so you do not have to re-run with `optimizer_trace` to see how far off it was. It is the *tail* rather than the whole-run average that is reported, because a run that mixes badly early and recovers averages to a number describing neither half; and it stays quiet for runs with fewer than 25 post-burn-in iterations, where the realised rate describes the starting scale rather than a failure to reach target.

## Post-SAEM Finalization

After the SAEM iterations complete:

1.  **EBE Refinement**: Run the standard FOCE inner loop (BFGS optimization) warm-started from the SAEM ETAs to obtain final empirical Bayes estimates
2.  **Combined-error additive-collapse report**: for `combined(PROP, ADD)` residual-error models, when SAEM has left a *free* additive component `ADD` at or below `1e-3` — the detection band just above its `exp(-8) ≈ 3.35e-4` optimizer lower bound — the fit carries a warning saying so. It is a report, not a repair — ferx once ran a FOCEI marginal-likelihood polish here and adopted it if it lowered the OFV, and that silent second fit was removed in favour of the warning. The channel it was papering over is fixed at source: the σ M-step now takes a [damped σ step](#stochastic-approximation-update) instead of assigning a single draw’s maximiser (issue \#1445), so the collapse it guarded against no longer happens on a `combined()` model whose additive term is identified. The warning remains, because an additive term that genuinely is *not* identified in the data will still land on the bound and you should see that: check it yourself (RSE, σ-correlation, profile likelihood), and on sparse data prefer the importance-sampling −2LL over the Laplace OFV when judging whether the additive term is real.
3.  **Reported OFV**: Report NONMEM’s SAEM objective (`SAEMOBJ`, `saem_ofv = saem`, the default; not a likelihood) at the final estimates as `ofv`. The importance-sampled `−2 log L` (NONMEM `$EST METHOD=IMP EONLY=1`, `saem_ofv = imp`) is the explicit follow-up. There is no AIC or BIC for it (`aic` / `bic` are `None` / `null`, as NONMEM reports none); the FOCE/Laplace objective at the same estimates is kept as a separately labelled diagnostic (see [The reported OFV](#saem-reported-ofv))
4.  **Covariance Step**: Optionally compute standard errors via the covariance step’s Hessian (same method as FOCE: the exact R matrix in scope, the finite-difference stencil outside it) — on the FOCEI objective for an all-Gaussian model, and on the quadrature marginal when the model has a non-Gaussian endpoint (see [below](#saem-covariance-non-gaussian))
5.  **Diagnostics**: Compute PRED, IPRED, CWRES, IWRES for each subject

### The reported OFV

SAEM maximises the exact marginal likelihood but produces no usable value of it. NONMEM reports its **`SAEMOBJ`** for the SAEM step, a stochastic-approximation readout of the complete-data objective that is *not a likelihood*, and follows `METHOD=SAEM` with `METHOD=IMP EONLY=1` when the marginal `−2 log L` is wanted. ferx does the same: the `ofv` of a SAEM fit is the SAEM objective, and the importance-sampled `−2 log L` is the explicit follow-up (`saem_ofv = imp`, or `method = [saem, imp]` with `imp_eval_only = true`). **Do not compare the SAEM objective across models or with a FOCE/FOCEI/IMP objective**: it is −2210 on the shared-θ anchor where the exact marginal is −1199. AIC and BIC are therefore absent under the default (`FitResult::aic` / `bic` are `None`, `aic: null` in `fit.yaml`; model search and the other ranking tools stop with an error naming `saem_ofv = imp`). Set `saem_ofv = imp`, `agq` or `focei` for information criteria, built from that likelihood value; rank models by the importance-sampled objective (see [the `iiv_on_ruv` example](../estimation/importance-sampling.llms.md#adaptive-evaluation) for why the Laplace value is biased where SAEM is usually chosen). Under `bloq_method = m3` with proportional or combined error, the FOCEI value (`saem_ofv = focei`, and the separately labelled FOCE/Laplace diagnostic) is also biased low; see [FOCEI with M3](../estimation/foce.llms.md#focei-m3-prediction-dependent-variance).

    [fit_options]
      method           = saem
      saem_ofv         = saem    # saem (default) | imp | agq | focei
      saem_ofv_samples = 3000    # importance samples per subject, saem_ofv = imp
      saem_ofv_nodes   = 11      # nodes per random effect, saem_ofv = agq

| `saem_ofv` | `ofv` | AIC, BIC | Notes |
|----|----|----|----|
| `saem` (default) | NONMEM’s `SAEMOBJ` | none (`None`) | Free (accumulated from the E-step’s draws). IOV models (an IOV-only model included) average the joint density of data, η and κ draws; a model with no random effects at all reports the data `−2 log L`. A mixture has no NONMEM-anchored convention, so it reports the `imp` value **with a warning** naming the fallback. |
| `imp` | importance-sampled `−2 log L`, NONMEM `IMP EONLY=1` | from `ofv` | `saem_ofv_samples` draws per subject (3000, the `ISAMPLE=3000` setting the [NONMEM comparison](../estimation/importance-sampling.llms.md#nonmem-comparison) uses), seeded by `imp_seed` so two runs agree to the bit. Carries a Monte-Carlo standard error. |
| `agq` | adaptive Gauss–Hermite quadrature at the final estimates | from `ofv` | Deterministic and exact up to the node count; `saem_ofv_nodes ^ n_eta` evaluations per subject, so up to three random effects. A mixture, a model with more random effects, or an IOV model whose stacked grid (`n_eta + n_occ·n_kappa` dimensions) exceeds the quadrature grid limit falls back to `imp` with a warning. A natural cross-check of the IS value. |
| `focei` | the FOCE/Laplace objective | from `ofv` | The behaviour before \#2973, and the value that is directly comparable with a FOCE/FOCEI fit. |

#### What the SAEM objective is

$$\text{SAEMOBJ} = \sum_i -2\log\Big(\tfrac1K\sum_k p(y_i,\eta_{ik}\mid\theta,\Omega,\sigma)\Big)$$

the joint density of the data and the random effects, **no `2π` constants** (neither `N_obs·log 2π` nor `NIND·NETA·log 2π`; `log|Ω|` and `log σ²` are in), averaged *inside* the log. During burn-in the average runs over the chain states of the current iteration; in the accumulation phase over the draws **and the iterations**, which is the value NONMEM prints last. ferx keeps a running log-sum-exp of the joint density per subject over its convergence phase (one draw per iteration, scored under the parameters the iteration ends with; it is the plain mean whatever `saem_step_exponent` is), so the objective costs nothing beyond the NLL cache the E-step already refreshes.

This was established on NONMEM 7.6.0 with a linear-Gaussian model where the posterior expectation $E[-2\log p]$ and the marginal are closed-form, and it explains the offset the committed SAEM runs show against the posterior expectation: the log of a mean of many posterior draws sits $n_\eta(\ln 2 - 1) = -0.307$ per subject per random effect below $E[-2\log p]$ (`linear_gaussian_offset_from_the_posterior_expectation_is_ln2_minus_one` reproduces it in closed form). On the ten committed runs `(SAEMOBJ − E[−2 log p]) / (N·n_η)` is 0.299–0.323, mean 0.312 (a non-Gaussian posterior moves it; a constant `1 − ln 2 = 0.307`, `ln(2π)/6 = 0.306` or `1/π = 0.318` each sits within 2.5 standard errors of that mean but none within the scatter, which is why the closed-form experiment, not the anchors, settles it). `IMP EONLY=1` prints the marginal `−2 log L` without `N_obs·log 2π` and with the `NIND·NETA·log 2π` term, which is what ferx’s importance-sampled readout reports.

##### Against NONMEM’s printed SAEMOBJ

A complete ferx SAEM fit (default settings, the committed `*_fit.ferx` models) against NONMEM’s own printed SAEMOBJ. Both sides are one Monte-Carlo run with its own estimates, so the difference is the two runs’ spread, not a convention gap. The ferx column was measured on macOS arm64 at the \#3433 change (default `saem_step_exponent = 0.6`):

| anchor | NONMEM `SAEMOBJ` | ferx | (ferx − NONMEM) / (N·n_η) |
|----|---:|---:|---:|
| `covmuref_additive_saem` | −1855.592 | −1855.966 | −0.003 |
| `covmuref_power_saem` | −1887.202 | −1886.087 | +0.009 |
| `covmuref_shared_saem` | −2210.147 | −2177.281 | +0.219 |
| `covmuref_anchor_a_saem` | −2210.552 | −2178.885 | +0.211 |
| `covmuref_anchor_b_saem` | −2210.896 | −2178.885 | +0.213 |
| `logit_fraction_saem` (ODE) | −4603.996 | −4602.172 | +0.010 |
| `saem_additive_mu` | 151.755 | 151.733 | −0.004 |

On the four single-group anchors the worst is 0.010 per subject per random effect, a thirtieth of the 0.31 by which the posterior expectation differs.

##### The shared-covariate anchors: two basins

The three anchors on the shared-covariate dataset (5 ETAs, 30 subjects) are a different case: at the default settings ferx’s seed 1 lands in a **worse local optimum**, not on a different objective (#3497). The likelihood of this dataset has two basins. In the second, subject 2 sits in the flip-flop mode of its V1/KA posterior (η_V1 ≈ −1.8, η_KA ≈ −1.0 instead of ≈ 0.1 and ≈ 1.0), and that one subject doubles ω²(V1) to about 0.23 against NONMEM’s 0.111; the larger ω²(V1) in turn makes the flip-flop mode cheaper to stay in. The importance-sampled −2 log L (`saem_ofv = imp`) at those estimates is about −1170, against −1199.4 in the main basin, so the second basin is genuinely worse, and the SAEMOBJ of a fit there is correctly about 0.2 per subject per random effect higher. Which basin a run reaches is decided early in the exploration phase: seed 1 stays in the second one at 2000 exploration iterations as at 150.

| shared-dataset anchor | default (`rw`), seed 1 | main basin, seeds 1–15 | `saem_kernel = imh`, seed 1 | `imh`, seeds 1–15 |
|----|---:|---:|---:|---:|
| `covmuref_shared_saem` | −2177.281 (+0.219) | 9 of 15 | −2212.898 (−0.018) | −2213.29 … −2205.45 (15 of 15) |
| `covmuref_anchor_a_saem` | −2178.885 (+0.211) | 9 of 15 | −2211.910 (−0.009) | −2213.06 … −2207.51 (15 of 15) |
| `covmuref_anchor_b_saem` | −2178.885 (+0.213) | 9 of 15 | −2211.910 (−0.007) | −2213.06 … −2207.51 (15 of 15) |

NONMEM 7.6.0 on `covmuref_shared_saem.ctl` (`ISAMPLE=10` chains per subject, 2000 + 1000 iterations) reaches the main basin on each of seeds 1–5: SAEMOBJ −2210.96, −2210.42, −2210.29, −2210.60, −2210.56, `IMP EONLY` −1199.4 to −1199.8. ferx’s default single random-walk chain reaches it on 9 of 15 seeds; the f-SAEM kernel, whose proposal is centred on each subject’s conditional mode found from the prior mean, on all 15, with a mean SAEMOBJ of −2210.24 (−0.001 per subject per random effect from NONMEM’s committed −2210.147). Within the main basin the objective agrees, so the readout is not in question. The earlier rows of this table (−2208.459 and −2216.564) were seed 1 landing in the main basin; bisecting from the commit that wrote them puts the move at \#3021, which hashed the per-subject random streams and so gave seed 1 a different Monte Carlo path, not a different estimator.

`src/estimation/saem_objective_tests.rs` asserts 0.04 on the three fastest single-group anchors and on `covmuref_shared_saem` under `saem_kernel = imh`; under the random walk that assertion would test which basin seed 1 falls into.

#### Where it is reported, and explicit stages

- **Console / summary file:** the OFV row reads `OFV (SAEM objective, NONMEM SAEMOBJ convention; not a likelihood)` (or `OFV (IS -2LL, NONMEM IMP EONLY=1; MC SE = …, K = …)`, `OFV (AGQ -2LL, n nodes)`), followed by `FOCE/Laplace OFV (diagnostic)`. The verbose progress line `SAEM completed. FOCE/Laplace OFV = …` is that diagnostic, printed before the covariance step.
- **`fit.yaml`:** `objective_function` carries `ofv_type: saem_objective` (or `importance_sampling`, `agq`), `ofv_mc_standard_error`, `ofv_n_samples` (or `ofv_n_nodes`) and `ofv_foce_laplace`. A `saem_ofv = focei` fit carries none of these.
- **R / Rust:** `FitResult.saem_objective` (`fit$saem_objective`) holds the kind, SE, sample or node count and `foce_ofv`; `FitResult.importance_sampling` holds the full IS result (ESS, low-ESS subjects). Both are stored in `.fitrx`.

To compare a SAEM fit with a FOCE/FOCEI fit, use `saem_objective.foce_ofv` (or set `saem_ofv = focei`); the two numbers are different integrals and are not interchangeable.

**Explicit stages still work.** `method = [saem, imp]` with `imp_eval_only = true` is the same workflow spelled out: its IS value (at `imp_samples`, default 1000) becomes the reported `ofv` under the default and under `saem_ofv = imp`, with `saem_ofv_samples` unused. A chain with its own evaluator stage (`imp_eval_only`, or `agq_eval_only` with a trailing `laplace`) is never given a second readout. `imp_eval_only = true` is required for the `imp` stage: without it the stage is an estimator (NONMEM `METHOD=IMP`) and re-fits θ/Ω/σ.

The IS evaluation starts each subject’s proposal from the final EBE refinement in step 1 and adapts it over `imp_adapt_passes` pilot passes (default 5; see [Adaptive evaluation](../estimation/importance-sampling.llms.md#adaptive-evaluation)), so for a subject still listed under `low_ess_subjects`, check that refinement’s EBE and Hessian first. See [Importance Sampling (IMP)](../estimation/importance-sampling.llms.md#evaluation-only-mode-imp_eval_only-true).

#### Cost and node count

The readout runs once, after the iterations: `imp_adapt_passes` pilot passes that fit each subject’s proposal (default 5) and one final pass of `saem_ofv_samples` draws. The pilots draw `saem_ofv_pilot_samples` each (default 300, a tenth of K), so the readout costs `5 × 300 + 3000` posterior evaluations per subject rather than the `6 × 3000` of full-size pilots. The final pass is always K, so the estimate stays unbiased; the pilots only place the proposal. Measured on `pk1_saem` (500 subjects, 3 random effects): MC SE 0.454 at full-size pilots, 0.467 at 500, 0.475 at 300 (the default), 0.487 at 200; the minimum per-subject ESS/K goes 0.72, 0.69, 0.66, 0.61, and the value moves by 0.02–0.13, well inside the SE. `saem_ofv_pilot_samples = 0` restores full-size pilots, which is bit-identical to the readout before the option existed.

Measured as user-space instructions (`--threads 1`, 500 subjects × 6 observations, 3 random effects; the `focei` column is the pre-#2973 behaviour, identical code up to the readout):

| bench fit | `focei` | `imp`, full-size pilots | `imp` (default) | `agq` (11 nodes) |
|----|---:|---:|---:|---:|
| `pk1_saem` (analytic, 150 + 250) | 27.47 G | 96.43 G (3.5×) | 44.23 G (1.6×) | ≈ 1.13× |
| `pk1_saem_short` (analytic, short schedule) | 3.49 G | 72.45 G (21×) | 20.25 G (5.8×) | ≈ 2.0× |
| `pk1_ode_saem` (ODE, 150 + 250) | 81.58 G | 365.72 G (4.5×) | 152.16 G (1.9×) | ≈ 1.09× |

What remains is the likelihood itself: 30% of the readout is `exp`/`expm1`/`log` in the closed-form prediction, the individual-parameter program and the Student-t density, and the draws are the same draws a NONMEM `EONLY=1` iteration makes. The readout is a fixed cost per subject, so it dominates a short schedule and is a minority of a full one. Lower `saem_ofv_samples` (the standard error scales as 1/√K), or choose `saem_ofv = agq` on a model with up to three random effects, where it costs a twentieth as much; `saem_ofv = focei` skips it. The estimates and sdtab are bit-identical under all of them, since the readout never feeds back into the fit.

The node count default is measured. On `pk1_saem` the `agq` readout gives 5224.76, 5221.22, 5220.31 and 5220.21 at 5, 7, 11 and 15 nodes, against 5220.28 ± 0.18 and 5220.41 ± 0.18 from the importance sampler at K = 20000 (two seeds), and 5219.9, 5219.8, 5219.5 (± 0.45) at the default K = 3000 (three seeds). Eleven nodes is 0.1 from the 15-node value, where seven is 1.0 away, so 11 is the default. The two evaluators agree where both are converged.

#### NONMEM validation

The importance sampler is checked against NONMEM `METHOD=SAEM` followed by `METHOD=IMP EONLY=1 NITER=10 ISAMPLE=3000` on the committed SAEM anchors (`nonmem_anchor/results/*.ext`, NONMEM 7.5.1). ferx evaluates its sampler at **NONMEM’s own SAEM estimates** (`THETA`, `OMEGA`, `SIGMA` from the SAEM table), so both numbers are the same integral at the same point and must agree within their Monte-Carlo errors. NONMEM’s error is the spread of its ten evaluation iterations (each an independent K = 3000 draw); ferx’s is `mc_standard_error`. The SAEM table’s own objective (`SAEMOBJ`) is shown to make the point of the change: it is not a likelihood, and it sits 700–1000 units from the exact marginal.

| anchor | NONMEM `SAEMOBJ` | NONMEM `EONLY` (SE) | ferx IS at NONMEM’s estimates (SE) | diff | z |
|----|---:|---:|---:|---:|---:|
| `covmuref_shared_saem` (#1620) | −2210.147 | −1199.382 (0.300) | −1199.331 (0.155) | +0.050 | +0.15 |
| `covmuref_additive_saem` (#619) | −1855.592 | −1178.442 (0.202) | −1178.691 (0.128) | −0.249 | −1.04 |
| `covmuref_power_saem` (#619) | −1887.202 | −1202.372 (0.199) | −1202.636 (0.129) | −0.264 | −1.11 |
| `covmuref_anchor_a_saem` (#1630) | −2210.552 | −1199.333 (0.136) | −1199.401 (0.154) | −0.068 | −0.33 |
| `covmuref_anchor_b_saem` (#1630) | −2210.896 | −1199.337 (0.138) | −1199.414 (0.156) | −0.077 | −0.37 |
| `logit_fraction_saem` (#918, ODE) | −4603.996 | −3698.448 (0.171) | −3698.480 (0.151) | −0.031 | −0.14 |

All six agree within 1.2 combined standard errors (worst 0.26 OFV units); the reference for this table is `tests/saem_objective_2973.rs`. Two further anchors that carry an `EONLY` objective were checked in their own tests and are not repeated: the mixture class-marginal (`tests/mixture_nonmem.rs`: ferx IS against NONMEM 300.8707) and the FREM reprex (`frem.qmd`: ferx 6866.6 ± 1.2 against NONMEM 7.6 6869.7, sd 1.2, at the same estimates). NONMEM’s `METHOD=SAEM` run is one chain’s draw, so ferx’s own SAEM estimates differ a little from NONMEM’s; that difference, not the objective, is what separates the two engines’ reported values on a default fit.

### Covariance step on a non-Gaussian model

SAEM, IMP and IMPMAP estimate the *exact* marginal likelihood. The covariance step differentiates a deterministic objective at their estimate, and by default that objective is FOCEI’s, a Laplace approximation. On an all-Gaussian model the two minima are close, which is what the NONMEM anchors of these methods pin. With a TTE, `[binary_model]` or CTMM endpoint they need not be: on `examples/tte_exponential.ferx` the exact minimum is at ω² = 0.071 and the FOCEI minimum at ω² = 0.29, so at the samplers’ estimates the FOCEI R matrix was indefinite, and the eigenvalue floor turned it into standard errors of 4–10 under `covariance_method = r` and 1e4–4e4 under `rsr` (#1781).

For `saem`, `imp` and `impmap` on such a model, R and S are now taken on the **7-node adaptive Gauss–Hermite marginal** — the objective of `method = laplace, n_agq = 7`, which is the exact marginal to quadrature accuracy — and the fit carries a `W_COV_QUADRATURE_OBJECTIVE` note saying so. Seven nodes per random effect: on the example above the ω² standard error moves by 2e-4 relative between seven and nine nodes, and is 11% low at three. The grid is `7^n_eta` nodes per subject, so the route takes up to three random effects. A mixture, a model with inter-occasion variability, or more than three random effects keeps the FOCEI objective and carries `W_COV_QUADRATURE_DECLINED`, whose remedy is to polish the estimate with a FOCEI stage.

| `tte_exponential`, SE(λ) | `r` before | `r` after | `rsr` before | `rsr` after | `s` before | `s` after |
|----|----|----|----|----|----|----|
| SAEM (λ = 0.03876) | 4.24 | 0.00859 | 1.3e4 | 0.00863 | 0.00854 | 0.00856 |
| IMP (λ = 0.03385) | 8.82 | 0.00818 | 3.6e4 | 0.00821 | 0.00830 | 0.00817 |
| IMPMAP (λ = 0.03359) | 9.76 | 0.00819 | 4.1e4 | 0.00823 | 0.00829 | 0.00815 |
| exact marginal, at its minimum |  | 0.00818 |  | 0.00823 |  | 0.00813 |
| NONMEM IMP (λ = 0.03370) |  | 0.00840 |  | 0.00835 |  | 0.00847 |

The exact-marginal row is computed outside ferx (brute-force quadrature over η); it is what `tests/sampler_covariance_non_gaussian.rs` bands each estimator against. `s` moves too, because its per-subject scores are now the quadrature marginal’s rather than FOCEI’s. Taken at each sampler’s *own* estimate instead, the same oracle agrees with every routed `r`, `s` and `rsr` SE to about 2e-3 relative — the default `fd_hessian_step` sets that, not the node count. SAEM’s row is the furthest off because its estimate is: its exact −2 log L is 166.879 against 166.527 at the minimum, where IMP and IMPMAP are within 0.001.

Separately, wherever R needs an eigenvalue floor (it is indefinite, or has an eigenvalue under `max(1e-10·λ_max, 1e-12)`) at an estimate its objective was never minimised at — a SAEM, IMP, IMPMAP or VI estimate — `r` and `rsr` no longer invert the floored matrix (`rsr` squared the floor): the step returns `S⁻¹` instead and says so in `W_COV_NON_STATIONARY_ESTIMATE`, or fails with that code when S is singular too. On `examples/ctmm_pd_2state.ferx`, whose clearance and volume are not separately identified, that is what happens after SAEM: no method gives that model usable standard errors, and the step now says why instead of reporting SEs of 1e2–5e7. The same fallback applies to an all-Gaussian SAEM, IMP or VI fit whose R needs the floor. There it is tested for which matrix it returns and how it is labelled, not yet against an external reference.

### Is the estimate a stationary point?

Whether R needs the floor does not say whether the estimate is stationary: R can be positive definite well away from the objective’s minimum. So after a SAEM, IMP, IMPMAP or VI fit whose R was kept, the step also takes the gradient g of the objective R differentiates, at the estimate, and its Newton decrement ½·gᵀH⁻¹g, H the OFV Hessian ([\#2541](https://github.com/FeRx-NLME/ferx-core/issues/2541)). That is the OFV a Newton step would remove, and also the squared distance from the estimate to the objective’s minimum, measured in the standard errors of R⁻¹ (under `covariance_method = rsr` the reported standard errors are the sandwich’s, and the message says so). Above 1 OFV unit (one standard error) the step adds `W_COV_NON_STATIONARY_ESTIMATE`, giving the decrement and how to get SEs at a stationary point. It still returns the R-based standard errors: S⁻¹ is no better at that point, since its per-subject scores carry the non-zero mean gradient. The cost is one gradient evaluation, exact where the analytic outer gradient is and otherwise `2·n_free` objective evaluations. `report_final_gradient = false` does not skip it: that option turns off a reported number, and skipping this gradient would drop the warning instead.

The threshold was measured on Linux, the reference platform for fit numbers:

| model | fit | decrement (OFV units) | warns |
|----|----|----|----|
| `warfarin`, `two_cpt_oral_cov`, `mbma_placebo`, `warfarin_iov_saem`, `tte_exponential` | FOCE / FOCEI | ≤ 7e-9 | no |
| `warfarin`, `two_cpt_oral_cov` | SAEM (4 seeds), IMP, IMPMAP | 8e-6 – 0.082 | no |
| `tte_exponential` (7-node quadrature objective) | SAEM (2 seeds), IMP, IMPMAP | 3e-4 – 0.343 | no |
| `warfarin_iov_saem` | SAEM, `seed = 2` (0.43 OFV above FOCEI) | 0.415 | no |
| `two_cpt_oral_cov`, full 5×5 `block_omega` (23 free parameters) | SAEM 500 + 2000 iterations, IMPMAP (0.09 OFV above FOCEI) | 0.087 / 0.094 | no |
| the same block model | SAEM, `seed = 3` (22.7 OFV above FOCEI) | 1.05 | yes |
| `warfarin`, `two_cpt_oral_cov`, the block model | VI (1.3–3.2 OFV above FOCEI) | 1.43 / 3.24 / 3.44 | yes |
| `tests/data/mbma_placebo` | SAEM, 5 runs with positive-definite R (1.3–3.6 OFV above FOCEI) | 1.46 – 5.35 | yes |

These are Linux numbers from before [\#1688](https://github.com/FeRx-NLME/ferx-core/issues/1688). macOS then gave the same ones on every model except `mbma_placebo`, where SAEM took a different path and stopped further from the optimum (decrements 4.0–14.9).

On `mbma_placebo` this is what flags the `seed = 2` fit ([below](#saem-standard-errors)).

The test is local. An estimate at or near a *different* stationary point passes it: SAEM with `seed = 2` on `two_cpt_oral_cov` stops 39 OFV above the FOCEI minimum with a decrement of 0.25, and `seed = 12345` on the block model 29 OFV above with 0.41.

### Standard errors at a SAEM estimate

The covariance step reads R and S off the FOCEI objective (or the quadrature marginal above) at SAEM’s estimate. SAEM approximates its minimum stochastically, so on a weakly identified model the estimate can stop away from it even when both objectives share their minimum. On the 6-study `tests/data/mbma_placebo` model, η enters linearly with a fixed residual, so FOCEI *is* the exact likelihood (minimum −2 log L 97.07). Five SAEM runs (three seeds at the default length, two at 500 + 2000 iterations) stopped 1–11 units above that, all reporting `converged` ([\#2536](https://github.com/FeRx-NLME/ferx-core/issues/2536); macOS arm64; on Linux the same runs stop 1.3–11.6 units above, seed 2 at 98.35 with a decrement of 1.46, which warns too). The cause was that model’s one-line `BASE = TVE0 + PLACEBO + ETA_E0 + KAPPA_ARM`, which before [\#2544](https://github.com/FeRx-NLME/ferx-core/issues/2544) left TVE0 un-mu-referenced. With TVE0 mu-referenced, SAEM on seeds 12345, 2, 3, 7, 11 lands at 97.33–98.39 for `E0 = TVE0 + ETA_E0` on a line of its own and, since \#2544, at 97.21–98.88 for the one-line spelling (macOS arm64; per seed the two differ, since the sums associate differently, but the spread is the same — [Additive mu-references](#saem-mstep-additive)). The rows below are the one-line model before \#2544, the shape a line whose theta is also read elsewhere still has:

| fit | −2 log L | TVE0 | ω² | covariance step |
|----|----|----|----|----|
| FOCEI | 97.07 | 48.58 ± 0.95 | 4.81 ± 2.99 | computed |
| SAEM, default seed | 107.92 | 43.85 | 30.3 | fails, `W_COV_NON_STATIONARY_ESTIMATE` |
| SAEM, `seed = 2` | 102.10 | 46.65 ± 2.82 | 10.7 ± 14.8 | computed, `W_COV_NON_STATIONARY_ESTIMATE` (decrement 14.9) |

Whether R is positive definite at such a point decides only which form of `W_COV_NON_STATIONARY_ESTIMATE` the step gives, not whether the estimate is stationary: the two SAEM rows are equally far from it. The default seed fails; at `seed = 2` the SEs are reported, with the gradient form of the warning ([above](#saem-stationarity); before [\#2541](https://github.com/FeRx-NLME/ferx-core/issues/2541) they came with none). They are 3× (TVE0) and 5× (ω²) the FOCEI ones; do not report them as SEs of the fit. What works:

- **`method = [saem, focei]`.** The FOCEI stage finishes at the FOCEI minimum and takes R there. Its estimates and SEs are FOCEI’s (on the model above, equal to a plain FOCEI fit to six figures), not the SAEM estimate’s. For an all-Gaussian model this is the fit to report SEs from.
- **`sir = true`** samples a proposal built from R with its eigenvalues made positive, weighted by the FOCEI objective (FOCE without interaction), whose minimum need not be the SAEM estimate. On the model above it ran with an effective sample size of 21 of 1000, and its TVE0 interval \[45.1, 51.2\] excludes the SAEM estimate, because the weights pull towards the FOCEI minimum.
- **`covariance_method = s`** needs more subjects than free parameters: S is a sum of one rank-one term per subject. With 6 subjects and 24 free parameters it is singular at every estimate, which the failure message states. `rsr` never inverts S but needs R positive definite.

## Conditional Distribution (conditional mode vs. distribution)

The post-SAEM finalization above produces the conditional **mode** of each subject’s random effects — the empirical Bayes estimate (EBE), the single most probable \\ \_i \\. That is a point estimate. SAEM’s MCMC E-step is, however, already sampling each subject’s full **conditional distribution** \\ p(\_i y_i; ) \\; the mode discards everything but its peak.

Set `conddist = true` to run an opt-in post-fit pass that characterises that distribution. With the population parameters fixed at their converged values, one chain per subject is started at the EBE mode, sampled with the fit’s kernel, and its draws are *accumulated* rather than discarded. In a mixture model a subject is sampled in its most likely class (MIXEST), the class of its reported mode, so its SD does not include the uncertainty about the class. The pass reports, per subject:

- the **conditional mean** \\ \[\_i y_i\] \\,
- the **conditional SD** \\ (\_i y_i) \\,
- optionally the raw draws (`conddist_keep_samples = true`), and
- a distribution-based **η-shrinkage**, \\ 1 - \_i(\_i)/\\, reported alongside the usual mode-based `shrinkage_eta`.

This mirrors the conditional-mode vs. conditional-distribution distinction in **saemix** (`map.saemix` vs `conddist.saemix`; Comets, Lavenu & Lavielle, *J. Stat. Soft.* 80(3), 2017) and **Monolix** (the “Conditional Mode” vs “Conditional Distribution” tasks). Why prefer the distribution for diagnostics: EBEs and conditional means are shrunk toward the population, so η–covariate and η–η relationships built on them can be hidden or fabricated; samples from the conditional distribution are not shrinkage-biased.

Results are exposed on `FitResult.cond_dist` and written by the CLI to `{model}-conddist.csv` (`ID, ETA, COND_MEAN, COND_SD, COND_MODE`), with the raw draws in `{model}-conddist-samples.csv` when retained.

### Which kernel, and what the numbers mean

`COND_MEAN` and `COND_SD` are Monte-Carlo estimates over `conddist_nsamp` draws of one chain. Their error falls as `SD / √ESS`, where ESS, the effective number of draws, is below `conddist_nsamp` when successive draws are correlated. The pass estimates each subject’s bulk ESS (rank-normalised, chain split in two, Geyer’s initial sequence; the smallest over the random effects, occasion effects included, never above `conddist_nsamp`) and warns when a subject’s falls below 10 % of `conddist_nsamp`, the limit of shinystan and bayesplot (Gabry et al. 2019), naming the number of subjects and the smallest ESS. No warning does not mean a small error: at the default 200 draws the error is about `SD / 14` at best. Raise `conddist_nsamp` (2,000 or more) where single subjects matter. For R-hat or the ESS of the SD, keep the draws (`conddist_keep_samples = true`).

- **`saem_kernel = rw` (default) and `imh`**: the random-walk kernels of the E-step (block, componentwise, and per occasion), their step sizes adapted during the burn-in.
- **a [set of kernels](#saem-kernels)**, such as `saem_kernel = ferx`: the same kernels in the same order as in the fit. `hmc` takes its scale from the curvature at the subject’s mode at the final parameters, where the chain starts; `jump` goes to the modes the fit found for the subject, followed to those parameters. With `[hmc 1]` nothing is adapted and the draws are close to independent. Where `hmc` cannot serve a subject the random walk takes its place.

Use `hmc` when the mean or SD of single subjects matter, above all with precise assays or occasion effects, where the walk can stay far from the posterior. Measured against quadrature with 4,000 draws: the root-mean-square error of the conditional mean, in posterior SDs, and the sum over subjects of the smallest ESS over η per 10⁹ instructions of the pass.

| Data | error, `rw` | error, `hmc` | ESS / 10⁹, `rw` | ESS / 10⁹, `hmc` |
|----|----|----|----|----|
| warfarin | 0.028 | 0.014 | 1,200 | 15,000 |
| 2 samples per subject | 0.024 | 0.016 | 6,100 | 15,000 |
| warfarin, 0.03 % assay error | 0.58 | 0.08 | 9 | 4,400 |
| 2 occasions | 0.082 | 0.016 | 320 | 10,000 |

One long tail stays hard. With the 0.03 % assay, subjects whose absorption rate is hardly determined have a thin, curved posterior; their ESS fell to 40 of 4,000 under `hmc` (SD up to 33 % too small), and 100,000 draws brought the largest error down to 0.1 SD for the mean and 17 % for the SD. A low ESS on a subject is the sign to raise `conddist_nsamp`. Neither the walks nor `hmc` alone crosses between well separated modes reliably; `saem_kernel = ferx` [proposes across](#saem-kernels).

### Validation against saemix and NONMEM

On the bundled warfarin data (10 subjects, 1-cpt oral, log-normal CL/V/KA, proportional error), all three engines converge to identical population parameters (TVCL 0.1327, TVV 7.737, TVKA 0.811), and ferx’s per-subject conditional distribution agrees with both references to within Monte-Carlo noise.

**vs saemix** (`conddist.saemix`):

| Quantity (per-subject η) | corr   | max\|diff\| | RMSE   |
|--------------------------|--------|-------------|--------|
| conditional mean         | 1.0000 | 0.0029      | 0.0011 |
| conditional SD           | 0.9913 | 0.0024      | 0.0009 |
| mode / MAP               | 1.0000 | 0.0002      | 0.0001 |

**vs NONMEM** (`$EST METHOD=SAEM` then `METHOD=IMP EONLY=1`; conditional moments read from the `.phi` file — `PHI(k) − log θ_k` is the η conditional mean, `sqrt(PHC(k,k))` the conditional SD):

| Quantity (per-subject η) | corr   | max\|diff\| | RMSE   |
|--------------------------|--------|-------------|--------|
| conditional mean         | 1.0000 | 0.0012      | 0.0004 |
| conditional SD           | 0.9987 | 0.0017      | 0.0004 |

(ferx `conddist_nsamp = 2000`. Comparison scripts: `tests/reference/saem_conddist/bench_saemix_conddist.R`, `tests/reference/saem_conddist/parse_nm_conddist.R`.)

### Validation of the logit closed-form M-step (#918)

Parallel dual first-order absorption (fast `KA1` / slow `KA2`) with the pathway fraction carrying logit-scale IIV — `FR1 = 1/(1 + exp(-(LOGIT_FR1 + ETA_FR1)))`. 60 subjects × 16 samples, simulated from the model itself (`nonmem_anchor/simulate_logit_fraction_data.py`); the NONMEM side writes the same relationship with explicit mu syntax (`MU_3 = THETA(3)`, `nonmem_anchor/logit_fraction_saem.ctl`, `METHOD=SAEM`). Both start at `FR1 = 0.4`, the mirror image of the truth.

| Quantity | truth | ferx SAEM (before \#918) | ferx SAEM | NONMEM SAEM |
|----|---:|---:|---:|---:|
| `LOGIT_FR1` | 0.4055 | 0.2462 | 0.3793 | 0.4219 |
| `FR1` = `inv_logit(LOGIT_FR1)` | 0.600 | 0.561 | 0.594 | 0.604 |
| `ω²(ETA_FR1)` (logit scale) | 0.25 | 0.326 | 0.186 | 0.183 |
| `CL` | 5.0 | 5.35 | 5.31 | 5.29 |
| `V` | 50.0 | 51.4 | 54.6 | 55.7 |

Before the fix the fraction’s typical value went through the numeric M-step and stalled short of the truth, with `ω²(ETA_FR1)` inflating to absorb the bias — the same θ / η-mean confounding the closed-form step exists to remove. The slow-gated `tests/saem_logit_mu_ref.rs` pins the comparison.

### Validation of the covariate mu-reference M-step (#619)

Two matched fixtures, 60 subjects × 7 samples each, simulated from the model under test (`nonmem_anchor/simulate_covmuref_data.py`; covariates constant within each subject, so the exact Gauss–Newton engine runs). The NONMEM side is `METHOD=SAEM` with the mu written out: the *nonlinear* `MU_1 = LOG(THETA(1) + (CRCL-90)*THETA(2))` for the additive renal gradient, the linear `MU_1 = LOG(THETA(1)) + THETA(2)*LOG(WT/70)` for the allometric exponent (`nonmem_anchor/covmuref_{additive,power}_saem.ctl`). Both engines start at the same values, deliberately away from the truth.

| Quantity | truth | start | ferx SAEM (before \#619) | ferx SAEM | NONMEM SAEM |
|----|---:|---:|---:|---:|---:|
| **additive:** `TVCL` | 5.0 | 4.0 | 3.990 | 4.921 | 4.917 |
| `TH_CRCL` | 0.05 | 0.02 | **0.0198** | 0.04179 | 0.04178 |
| `TVV` | 50 | 40 | 48.09 | 48.09 | 48.09 |
| `ω²(ETA_CL)` | 0.09 | 0.1 | 0.083 | 0.0403 | 0.0401 |
| `ω²(ETA_V)` | 0.04 | 0.1 | 0.0360 | 0.0358 | 0.0360 |
| **power:** `TVCL` | 5.0 | 4.0 | 4.919 | 4.787 | 4.788 |
| `TH_WT` | 0.75 | 0.3 | **0.332** | 0.9221 | 0.9213 |
| `TVV` | 50 | 40 | 49.51 | 49.50 | 49.52 |
| `ω²(ETA_CL)` | 0.09 | 0.1 | 0.0975 | 0.0701 | 0.0697 |
| `ω²(ETA_V)` | 0.04 | 0.1 | 0.0459 | 0.0460 | 0.0459 |

Before \#619 the covariate theta never left its start in either shape — the eta-frozen numerical M-step has no leverage on it once the sampled η have absorbed the covariate structure, and the `TVCL`/`TH_CRCL` pair reported a correlation of 1.00 with RSEs in the tens of thousands of percent. With the group step ferx and NONMEM agree to three or four figures on every parameter (`TH_CRCL` to 8e-6), including the shape NONMEM handles most efficiently. `tests/saem_covariate_mu_ref.rs` (slow-gated) pins both comparisons and an IMP twin.

The **time-varying** engine has no NONMEM SAEM comparator (NONMEM’s MU must be constant within a subject). On the fluconazole model that motivated \#619 (`CL = (TVCL_NR + (CKDCRCYS-90)*THETA_CLCKD) * exp(ETA_CL)`, CKDCRCYS changing within 27 of 31 subjects, SAEM seed 123) the renal gradient moves from a frozen 1.96 (start 2.0) to 1.18 and `TVCL_NR` from 153.9 (start 150) to 109.0, against NONMEM FOCE’s 1.41 and 122; the remaining distance to NONMEM’s OFV on that dataset predates this change and is tracked with the FOCEI comparison of the same model.

### Validation of the joint M-step for a shared theta (#1620)

`examples/two_cpt_oral_cov.ferx` on its bundled data, where `CL` and `V1` both read `THETA_WT`. The NONMEM side writes both mu’s linear in the shared `THETA(6)` (`nonmem_anchor/covmuref_shared_{saem,impmap}.ctl`, NONMEM 7.6.0); both engines start from the bundled model’s values. SAEM is seed 1 at 150/250 iterations.

| Quantity | ferx SAEM (before \#1620) | ferx SAEM | NONMEM SAEM | ferx IMPMAP (before) | ferx IMPMAP | NONMEM IMPMAP |
|----|---:|---:|---:|---:|---:|---:|
| `THETA_WT` | **0.0101** | 0.6479 | 0.6618 | 0.5684 | 0.6725 | 0.6621 |
| `THETA_CRCL` | 0.6454 | 0.5663 | 0.5645 | **0.3581** | 0.5622 | 0.5630 |
| `TVCL` | 4.972 | 4.940 | 4.940 | **4.744** | 4.939 | 4.940 |

Before \#1620 the second mu-reference was declined and the first one’s M-step moved `THETA_WT` with `ETA_V1` left as drawn, so `φ_V1` absorbed V1’s half of every move: SAEM drove the exponent to its 0.01 lower bound at seed 1, under `score_sa` and at 300/700 (seeds 2 and 3 stopped at 0.096 and 0.239), and IMPMAP pulled the renal exponent down with it. Seeds 2 and 3 now give `THETA_WT` 0.627 and 0.662, the 300/700 schedule 0.672 and `mstep_solver = score_sa` 0.648. Models whose mu-references share no theta are bit-identical to before. ferx IMPMAP’s variance components on this model sit away from NONMEM’s whether or not a theta is shared ([\#1629](https://github.com/FeRx-NLME/ferx-core/issues/1629)), so the table compares the joint group’s own coordinates. `tests/saem_covariate_mu_ref.rs` (slow-gated) pins the table’s two “after” columns and the `score_sa` and 300/700 runs against NONMEM; seeds 2 and 3 are reported here, not tested.

### Validation of a group reading another eta’s anchor (#1630)

Two exact reparameterisations of `examples/two_cpt_oral_cov.ferx` on its bundled data, each against NONMEM 7.6.0 `METHOD=SAEM` on the same model (`nonmem_anchor/covmuref_anchor_{a,b}_saem.ctl`) and against ferx on the control that writes `V1 = TVV1 * (WT/70)^THETA_WT_V1 * exp(ETA_V1)` directly:

- **A**: `V1 = TVCL * TH_R * (WT/70)^THETA_WT_V1 * exp(ETA_V1)` reads `TVCL`, whose eta has its own covariate mu-reference;
- **B**: `V1 = TVV2 * TH_R * (WT/70)^THETA_WT_V1 * exp(ETA_V1)` reads `TVV2`, the plain anchor of `V2 = TVV2 * exp(ETA_V2)`.

| Quantity | A before | A after | NONMEM A | B before | B after | NONMEM B |
|----|---:|---:|---:|---:|---:|---:|
| OFV (ferx, seed 1, 150/250) | **−1184.06** | −1199.28 | −1199.33 (IMP) | −1197.70 | −1199.28 | −1199.34 (IMP) |
| `THETA_CRCL` | **0.2137** | 0.5566 | 0.5564 | 0.5568 | 0.5566 | 0.5563 |
| typical V1 | **41.1** | 48.24 | 48.14 | 45.1 | 48.24 | 48.22 |
| `THETA_WT_V1`, 300/700 | 0.338 | 0.597 | 0.586 | **0.402** | 0.597 | 0.591 |

The control gives the same “after” numbers to every printed digit, on seeds 1, 2 and 3 and at 300/700. That is expected: with the fix, each fixture’s M-step is the control’s written in other coordinates. Before the fix, A’s OFV was −1184.06 / −1171.40 / −1189.06 over seeds 1/2/3, and B’s `THETA_WT_V1` at 150/250 was 0.68 / 1.07 / 0.63 against FOCEI’s 0.577. `tests/saem_covariate_mu_ref.rs` (slow-gated) pins A at 150/250 and B at 300/700 against NONMEM.

## Inter-Occasion Variability (IOV)

`method = saem` supports models with `kappa` declarations (`n_kappa > 0`). IOV is handled with a per-occasion Gibbs Metropolis-Hastings step interleaved with the standard eta MH:

- **E-step**: After sampling $\eta$, one MH proposal is made for each occasion’s $\kappa_k$. Both the eta and kappa samplers target the correct conditional distributions: $p(\eta | \kappa, \theta, \text{data})$ and $p(\kappa_k | \eta, \theta, \text{data})$ respectively.
- **SA update**: $S_2^{\text{iov}} \leftarrow (1 - \gamma_k) S_2^{\text{iov}} + \gamma_k \cdot \frac{1}{N_{\text{occ}}} \sum_i \sum_k \kappa_{ik} \kappa_{ik}^T$
- **M-step**: $\Omega_{\text{iov}} = S_2^{\text{iov}}$ (analytic update, same structure as the BSV omega M-step).

No additional configuration is required; `method = saem` works for both BSV-only and IOV models.

## Models with no random effects are rejected

SAEM is an EM algorithm *over the random effects*. A model that declares none (`n_eta = 0` — see [no omega at all](../model-file/parameters.llms.md#no-omega-at-all-fixed-effects-only-naive-pooled-fits)) has an empty E-step: there is nothing to sample and the stochastic approximation has nothing to average, leaving an M-step that is plain maximum likelihood on θ/σ. Left to run, it terminates on its own criterion slightly short of the optimum — on the `one_cpt_iv` zero-Ω anchor it reports converged at OFV −269.599 where FOCEI reaches −269.637.

Rather than return a quietly-wrong answer, `method = saem` errors at `n_eta = 0`:

``` text
method = saem requires at least one random effect (n_eta = 0). SAEM is an EM over
the random effects, so with none declared its E-step is empty and it only
approaches the objective that FOCE/FOCEI minimise exactly. Use method = foce,
focei, or laplace for a fixed-effects-only (naive-pooled) model.
```

The check runs in the same validation pass as `ferx check`, and fires if `saem` appears **anywhere** in a `method = [...]` chain — so `method = [saem, focei]` fails up front rather than after the SAEM stage has already run.

`imp`, `impmap` and `bayes` are rejected at `n_eta = 0` in the same pass, under the code `E_METHOD_NO_RANDOM_EFFECTS` (#1007) — each integrates over the random effects, and with none declared the marginal likelihood collapses to the observation likelihood FOCE/FOCEI already minimise exactly. Like the SAEM guard this fires anywhere in a chain, so `method = [focei, imp]` fails up front instead of after the FOCEI stage has run. Each of the three still refuses at run time as well, which is what a direct `fit()` caller bypassing `ferx check` sees.

## Configuration

    [fit_options]
      method        = saem
      n_exploration = 150      # Phase 1 iterations
      n_convergence = 250      # Phase 2 iterations
      n_mh_steps    = auto     # block-MH steps/subject/iteration, or `auto` (see above)
      n_leapfrog    = 0        # Set > 0 (e.g. 3) to use HMC instead of MH
      adapt_interval = 50      # Step-size adaptation frequency (interval rule)
      scale_adaptation = interval  # or robbins_monro
      omega_burnin  = 20       # Iterations to hold Ω fixed while the chain warms up
      saem_px       = false    # Parameter expansion of η's scale (see above)
      seed          = 12345    # RNG seed for reproducibility
      covariance    = true     # Compute standard errors

      # Conditional-distribution pass (opt-in; off by default)
      conddist              = true    # Estimate p(η_i | y_i) per subject after the fit
      conddist_nsamp        = 2000    # Retained MCMC draws per subject
      conddist_burnin       = 500     # Burn-in draws discarded before accumulation
      conddist_keep_samples = false   # Retain the raw draws (writes -conddist-samples.csv)

## Tuning Guide

### Not Converging

- Increase `n_exploration` (e.g., 300) to give more time for basin finding
- Increase `n_convergence` (e.g., 500) for a longer averaging window
- Raise `n_mh_steps` above what `auto` resolves to (e.g. 30-50) for better mixing in the E-step on hard surfaces. The rule caps at 20, the count calibrated to escape the basin trap observed on Emax PKPD with stressful initial values (see below), and it reaches that cap only at 8 observations per subject per η; an ODE-with-Form-C readout may need more proposals than either to fully decorrelate samples between M-step calls.

### PD-curve thetas collapse on cold start (Emax / sigmoid readouts)

A failure mode specific to models that read population thetas through a Form C `[scaling]` block (e.g. `y[CMT=N] = E0 + EMAX * effect^GAMMA / ...`) and score them via a per-CMT additive `[error_model]`: from stressful initial values (e.g. 1.5× truth) the M-step can lock the PD-curve thetas into a degenerate basin where `E0 → 0`, `EMAX` and `EC50` blow up, and `GAMMA` collapses below 1. The likelihood at the bad basin is only modestly worse than at truth (~150 OFV units on a 100-subject benchmark), so SAEM doesn’t back out on its own.

The underlying cause is MCMC sample correlation: with an early default `n_mh_steps = 3` the chain didn’t decorrelate enough between SAEM outer iterations, so the single-draw stochastic M-step received sticky correlated ETAs that biased the population-θ update toward the basin. The default was raised to 10 and then to 20 (alongside the componentwise kernel and the damped Ω step), which resolves this reliably across seeds at modest extra wall on the affected model and ~0% on simpler PK-only models.

This benchmark has 16 observations per subject against 2 η, so the `auto` rule resolves it to the same 20: **the count that closed this trap is unchanged on the model it was calibrated on** (#1459). Re-measuring it on `e7343462` at 6 seeds, the boundary collapse itself no longer reproduces at any count from 2 to 20 — `E0` lands at 1.83–2.02 against a truth of 2 and `GAMMA` at 0.89–1.08, never at a bound — but what 20 still buys is reproducibility along the EMAX/EC50 ridge: final-estimate distance 0.029 and cross-seed stability 0.044 at 20, against 0.076–0.173 and 0.090–0.160 at 4–8. That ridge is a property of the data, not of the sampler (FOCEI on the same dataset lands at EMAX 20.0 / EC50 1.78 where SAEM lands at 53.1 / 7.28), so report both endpoints and check several seeds on any Emax/Hill fit.

If you still see this signature (E0 hitting its lower bound, EMAX large, EC50 large) on a related Emax/Hill model:

1.  Try `n_mh_steps = 50` (above the `auto` cap of 20)
2.  Warm-start from a FOCEI fit (`method = [focei, saem]`)
3.  Run with several seeds and keep the lowest OFV

### Ω Collapses / Residual Error Inflates

On sparse data (few observations per subject) the variance components can collapse toward zero on the first iterations while the residual error absorbs the between-subject variability (e.g. tiny `omega` with a large additive `sigma`). The default `omega_burnin = 20` and the damped Ω SA step guard against this by keeping Ω near its starting value while the chain warms up. If it still occurs, raise `omega_burnin` (e.g. 40) and/or `n_mh_steps` so the chain reaches a representative spread before Ω is first estimated, then polish with `method = [saem, focei]`.

### Block Ω correlations near ±1 (rank-1 collapse)

For a `block_omega` (correlated) random-effects block, a faulty E-step/M-step coupling can drive **every** off-diagonal correlation toward ±1 while one variance collapses toward zero — a near rank-1 Ω that FOCEI on the same data does not show. The mechanism is the block proposal (preconditioned by `chol(Ω)`) plus the single-draw Ω M-step feeding correlation back into Ω during the `γ=1` exploration phase. ferx guards this by default with two mechanisms — the **componentwise MH kernel** and the **damped Ω SA step** described above — so on a poorly-identified 2-cpt model the SAEM Ω now matches the FOCEI/NONMEM estimate (e.g. corr(CL,V1) ≈ 0.67, corr(V1,V2) ≈ 0.4) across seeds instead of collapsing to ≈0.99. If you still see inflated block correlations, raise `n_mh_steps` (this also raises the componentwise sweep count `n_mh_steps / n_eta`) and run several seeds.

### The additive term of a `combined()` error model

Before ferx \#1445 the additive component of `combined(PROP, ADD)` could be driven onto its optimizer lower bound on sparse data where NONMEM’s own SAEM estimates a clearly non-zero value, and it got *worse* with more iterations. The cause was the σ half of the numerical M-step being assigned outright rather than averaged: the additive term of a combined model is often a **minority** variance component, identified only where $\sigma_{\text{add}}$ and $\sigma_{\text{prop}}\cdot f$ are comparable, and the conditional maximiser of a weakly identified variance component from a single η draw sits near zero a large fraction of the time. The [damped σ step](#stochastic-approximation-update) makes the estimate the average of that sequence rather than its last draw.

Anchored against NONMEM 7.5.1 `METHOD=SAEM` on the same 300-subject, median-one-observation dataset (`nonmem_anchor/saem_sparse_combined_saem.ctl` and `data/saem_sparse_combined.csv`, which is the fixture `tests/saem_combined_error.rs` scores; results in `nonmem_anchor/results/saem_sparse_combined_saem.ext`, read from the `.ext` because a SAEM+IMP chain truncates its listing):

|  | additive SD (truth 1.8) | proportional SD (truth 0.13) |
|----|----|----|
| NONMEM SAEM, `ISAMPLE=10` | 1.5425 | 0.1370 |
| NONMEM SAEM, `ISAMPLE=2` (its default) | 1.6463 | 0.1491 |
| ferx SAEM **after** \#1445, 8 seeds | 1.42 \[1.11, 1.75\] | 0.139 |
| ferx SAEM **before** \#1445, 3 seeds | 0.011 / 0.0025 / 0.011 | 0.135 |
| ferx FOCEI | 3.220 | 0.1200 |

ferx SAEM now agrees with NONMEM SAEM on the additive term to 8% of the simulation truth and on the proportional term to 1.5%, where before it sat four orders of magnitude below it. (NONMEM’s `ISAMPLE=2` default collapses the two weakly identified Ω diagonals on this design — 8.8e-4 and 0.032 against truths 0.15 and 0.69 — which is why the `ISAMPLE=10` arm is the headline; the σ estimate moves only from 1.65 to 1.54 between them.) On a real dataset, `ferx-testdata/cefepime_jordan` run64, NONMEM FOCEI estimates the additive RUV at 1.550 (`nm/run64.ext`, THETA(6)); ferx SAEM reports 1.16 \[0.97, 1.34\] after the change and ~1e-3 before it.

Note what the objective does **not** say here: on the simulated fixture the importance-sampled −2 log L is 3183.1 after against 3183.4 before, a 0.2 difference that is pure noise. That is not a defect in the comparison, it is the whole problem restated — a minority variance component is weakly identified, the likelihood is nearly flat in it, and an estimator that reports a single draw of a flat direction will wander to the boundary while barely moving the objective. Rank the two by the parameter against a known truth and an external engine, not by the likelihood they are nearly tied on.

The price is that σ now *lags*: it is a Robbins-Monro average over the convergence phase, so a run that is too short reports a σ still on its way down from the starting guess. If σ has clearly not settled, lengthen the run (`n_exploration` first, so averaging starts from an equilibrated chain) rather than reading the last value. If `ADD` still lands on its bound, it is genuinely not identified by the data — check it (RSE, σ-correlation, profile likelihood) rather than assuming the estimator.

### IIV on residual error (`iiv_on_ruv`): σ × ω_RUV ridge

With `iiv_on_ruv = ETA`, the residual is $Y = f + \varepsilon \exp(\eta_{\text{RUV}})$, so the residual variance is $\sigma^2 \exp(2\eta_{\text{RUV}})$. This form is invariant to $\eta_{\text{RUV}} \to \eta_{\text{RUV}} - c,\ \sigma \to \sigma\,e^{c}$ — $\sigma$ and a *shift* of $\eta_{\text{RUV}}$ are a degenerate pair. Unlike a mu-referenced structural $\eta$ (whose mean is folded into its typical value $\theta$ each M-step), $\eta_{\text{RUV}}$ has **no typical-value** $\theta$, so nothing absorbs its mean: it drifts along that degenerate direction, and because $\omega_{\text{RUV}}$ is estimated as $\overline{\eta_{\text{RUV}}^2}$ the drift injects a spurious $\text{mean}^2$ term that pumps $\sigma$ and $\omega_{\text{RUV}}$ **up together** — the runaway reported in issue \#895 ($\omega_{\text{RUV}}$ toward ~49, $\sigma$ toward its e⁵ ceiling), worst on FREM models with an extreme $\Omega$-diagonal scale range.

ferx fixes this by treating $\sigma$ as the residual-scale typical value: each iteration $\eta_{\text{RUV}}$ is **re-centred to zero mean**, absorbing the shift into $\sigma$ ($\eta_{\text{RUV}} \mathrel{-}= \overline{\eta_{\text{RUV}}}$, every RUV-scaled $\sigma \mathrel{\times}= e^{\overline{\eta_{\text{RUV}}}}$). Each subject’s residual variance is exactly unchanged, so the likelihood is untouched, but $E[\eta_{\text{RUV}}]=0$ is restored and $\omega_{\text{RUV}}$ measures the true variance. On the 475-subject FREM reprex this converges from both a too-small and a too-large $\sigma$ start, where it previously ran to $\omega_{\text{RUV}} \approx 49$. Re-measured on 2026-10-16 from the 5.5×-low start, it reaches $\omega_{\text{RUV}} = 0.269$, $\sigma = 0.174$ and an importance-sampled −2 log L of 6866.6 ± 1.2. NONMEM IMP reports 0.279 / 0.177 / 6852 ([FREM: `iiv_on_ruv`](../estimation/frem.llms.md#frem-iiv-on-ruv), which also covers why FOCEI is not an alternative on that model). Re-centring is applied only when **every** RUV-scaled $\sigma$ component is free to absorb the shift — this keeps each subject’s residual variance exactly unchanged. If any residual $\sigma$ component is FIXed (e.g. a fixed additive term of a combined error), scaling only the free component would leave the fixed part uncompensated, so re-centring is skipped and the growth caps below carry the load (a FIXed $\sigma$ already partially pins the mean).

Two growth caps remain as belt-and-braces backstops, both no-ops on a well-behaved fit:

- **σ growth cap** — each free RUV-scaled residual $\sigma$ is capped at $\approx 20\times$ its scale (a post-M-step clamp). A $\sigma$ whose own user upper bound is already tighter carries no separate cap — NLopt enforces that bound directly.
- **ω_RUV growth cap** — the RUV $\Omega$ variance is capped at $\approx 20\times$ its scale, applied as a correlation-preserving rescale of the RUV row/column so a block $\Omega$ stays positive-definite. A FIXed off-diagonal covariance with the RUV eta is left exactly as declared.

The reference “scale” is the *larger* of the starting value and the data-informed value the fit reaches by the end of the exploration phase, so a run started from a $\sigma$/$\omega_{\text{RUV}}$ guess many-fold below the truth is not spuriously clamped. If either cap ever binds (it should not, now that the drift is removed), SAEM warns that the split is weakly identified and suggests fixing $\sigma$.

### Slow Convergence

- Decrease `n_exploration` and `n_convergence` if parameters stabilize early
- Use `adapt_interval = 25` for faster step-size adaptation, or `scale_adaptation = robbins_monro` when the acceptance-rate warning says the scales never reached their target

### Reproducibility

- Always set `seed` for reproducible results
- Different seeds will produce slightly different estimates due to the stochastic nature of the algorithm

## Output

The SAEM iteration progress is printed to stderr:

    SAEM: 10 subjects, 3 ETAs, 400 total iter (150 explore + 250 converge)
      SAEM iter    1/400 [explore] γ=1.000  condNLL=95.244
      SAEM iter   50/400 [explore] γ=1.000  condNLL=56.705
      SAEM iter  150/400 [explore] γ=1.000  condNLL=46.071
      SAEM iter  200/400 [converge] γ=0.020  condNLL=36.799
      SAEM iter  400/400 [converge] γ=0.004  condNLL=38.096
    SAEM iterations complete. Computing final EBEs and OFV...
    SAEM completed. FOCE/Laplace OFV = ...
    Running covariance step...

The `FOCE/Laplace OFV = ...` line is printed **before** the covariance step starts (#893). It is the diagnostic value; the reported OFV (NONMEM’s SAEM objective by default, the importance-sampled `−2 log L` under `saem_ofv = imp`) follows in the final report. See [The reported OFV](#saem-reported-ofv). SAEM computes this value only at the very end, and the covariance matrix is often the most expensive part of the run — so seeing the OFV first lets you interrupt (Ctrl-C) when the OFV already rules the run out, instead of waiting for a covariance matrix you won’t use.

### Why `γ` (gamma) is shown

$\gamma_k$ is the **stochastic-approximation step size**, not a model quantity — it is intrinsic to the SAEM algorithm and tells you which phase the run is in and how aggressively the estimates are still moving:

- **Exploration** (`[explore]`, $k \le K_1$): $\gamma_k = 1$. Each iteration fully replaces the running sufficient statistics, so the chain roams freely toward the basin of the MLE.
- **Convergence** (`[converge]`, $k > K_1$): $\gamma_k = (k - K_1)^{-\alpha}$ (`saem_step_exponent`, default 0.6) decays toward zero. Updates shrink into a decreasing-weight average that damps the Monte-Carlo noise so the estimates settle. The printed value (e.g. `0.020`, `0.004`) is exactly this decaying weight applied to the Ω, θ, and σ updates each iteration.

### Why `condNLL` and not `OFV`

During the iterations ferx prints `condNLL`, the **conditional** (joint) negative log-likelihood summed over subjects, evaluated at the *current MH/HMC-sampled* etas:

$$\text{condNLL} = \sum_{i=1}^{N} \text{NLL}(\eta_i^{\text{sampled}})$$

This is a cheap per-iteration progress signal. It is **not** the marginal objective function value (OFV): it is evaluated at one stochastic draw of the random effects rather than integrated over their distribution, so unlike the FOCE/FOCEI outer-loop OFV it is noisy, will not decrease monotonically, and is **not comparable across runs** for model selection.

The reported **OFV** is computed only once, after the iterations finish: by default NONMEM’s SAEM objective (one refinement of the conditional modes), or under `saem_ofv = imp` the marginal $-2 \log L$ importance-sampled as NONMEM’s `IMP EONLY=1`, which is expensive; the `FOCE/Laplace OFV = ...` line is the Laplace diagnostic computed first. See [Post-SAEM Finalization](#post-saem-finalization).

(`NLL` = *negative log-likelihood*, i.e. $-\log L$. NONMEM’s `OFV = -2 \log L` is essentially `2 × NLL` plus a constant.)

`condNLL` should generally decrease during the exploration phase and stabilize during convergence.

## Footnotes

[^1]: Yu Y, Meng X-L (2011). To center or not to center: that is not the question. *J Comput Graph Stat* 20:531-570. There for samplers, one parameterisation after the other.
