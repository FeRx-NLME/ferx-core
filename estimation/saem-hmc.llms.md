# HMC in SAEM: sources and derivation

This page is the background of the kernel [`hmc`](../estimation/saem.llms.md#saem-hmc), which `saem_kernel = ferx` runs after two [proposals from the population](../estimation/saem.llms.md#saem-kernels) and the [jump](../estimation/saem.llms.md#saem-jump). What follows was measured with `hmc` alone: where each part of the kernel comes from, what was measured against it, and why a θ without a random effect may move together with the random effects.

## The transition

Each subject’s conditional mode $\hat z$ and the Gauss-Newton curvature there, $$H = G^\top R^{-1}G + \tfrac12\nabla R^\top R^{-2}\nabla R + \Omega^{-1},\qquad L L^\top = H^{-1},$$ define $z = \hat z + Lx$. $z$ holds η and the occasion effects, one block per occasion, or per group of each level under [nested levels](../model-file/iov.llms.md#nested-levels-scope), each with its level’s Ω as prior. The posterior of $x$ is close to a unit normal, on which one leapfrog step $\varepsilon$ rotates $(x, p)$ by $a$, $\cos a = 1-\varepsilon^2/2$, and conserves $\lVert p\rVert^2 + (1-\varepsilon^2/4)\lVert x\rVert^2$. Everything below follows from these two facts, so nothing is adapted.

| Part | Source |
|----|----|
| Leapfrog HMC with a Metropolis test | Neal 2011 (*Handbook of MCMC*, ch. 5) |
| Mode and Gauss-Newton curvature of each subject | f-SAEM’s proposal: Karimi, Lavielle and Moulines 2020, eq. 17, $J^\top J/\sigma^2+\Omega^{-1}$, here with FOCEI’s term for a variance that depends on η. As an HMC metric: Neal 2011, §4.1. In SAEM, a gradient-based proposal shaped per subject by a covariance that depends on the current state and parameters, never on the chain’s past: the anisotropic MALA of Allassonnière and Kuhn 2015 (*Comput. Stat. Data Anal.* 91:4–19) |
| Start | A draw from the normal at the mode with the inverse curvature (f-SAEM’s proposal distribution), once; the multi-start for the mode and this use of the distribution are our choice. A start at η = 0 left chains stranded where the posterior’s tail is heavy (a random effect on σ), and a start on the mode, which is no draw, pulled σ down |
| Proposal from the mode while Ω is held | f-SAEM’s independence proposal (Karimi, Lavielle and Moulines 2020), used there in the first 20 SAEM iterations only. Here at each renewal of the burn-in, from a t with 5 degrees of freedom, as `jump` draws, mixed with one of the prior’s scale, each part as likely as each mode: a defensive mixture (Hesterberg 1995), which bounds the ratio of posterior to proposal where the prior’s tails are no heavier than that t’s (a normal prior’s; not those of a t with 3 degrees of freedom). The 5 degrees of freedom (f-SAEM and saemix propose from a normal), the equal shares and the three proposals, at iterations 6, 11 and 16 (f-SAEM: each of its first 20), are our choices. No chain is put on its mode, except one whose density is zero after an M-step and whose new draw has none either |
| Quarter turn | $n a = \pi/2$ gives $\varepsilon = 2\sin(\pi/4n)$ |
| $n \ge 0.826\,d^{1/4}$ | The energy error is $\varepsilon^2(\lVert x'\rVert^2-\lVert x\rVert^2)/8$ and the acceptance about $2\Phi(-\sqrt d\,\varepsilon^2/8)$. The optimum 0.651 and the $d^{1/4}$ law: Beskos et al., arXiv 1001.4460, Theorem 4.1 (for large $d$) |
| $n \ge 2$ | Our choice: room to the stability limit |
| Step within ±20 % | Neal 2011, §3.2 (against periodicity) and the interval of his §3.3 |
| Second try with a smaller step | Delayed rejection: Modi, Barnett and Carpenter 2021 (arXiv 2110.00610), §3, with the probability of their eq. 31. The factor 5 is from their grid of 2, 5 and 10 |
| Second try only after an acceptance below 1/6 | Our choice, derived [below](#saem-hmc-second-try). That a second stage may depend on the first is Tierney and Mira 1999 and Green and Mira 2001 |
| Second try’s steps halved where the energy asks for it | The macro step of Tran, Kleppe and Bou-Rabee 2026 (arXiv 2610.16506, Algorithm 1), which is the step within an orbit of WALNUTS (Bou-Rabee, Carpenter, Kleppe and Liu, arXiv 2506.18746). Its use as the second stage of a delayed rejection, the tolerance ln 6 and the limit of four halvings are our choice |
| Renewal of mode and curvature | Our choice: when the Robbins-Monro steps of σ since the last one sum to one |
| A subject whose mode is not found | The Gauss-Newton curvature at the chain’s state, positive definite at any point, until a renewal finds the mode. A scale read from the state does not leave the target invariant: renewed every 14, 5 and 1 transitions on the narrow-tail posterior it put the mean of the absorption effect 20, 47 and 74 standard errors low and halved the upper tail or worse. So it is renewed in the exploration only and fixed through the averaging phase (adaptation that stops, as in Roberts and Rosenthal 2007); fixed, the same chain is within 0.6 standard errors. Our choice; on the prior’s scale, $\mathrm{chol}(\Omega)$, such a chain stood still through the averaging phase of a test fit |
| θ without a random effect | Conditional augmentation: van Dyk and Meng 2001, §2, after Meng and van Dyk 1997. Its use for a θ without a random effect in SAEM is ours |

## Alternatives measured

Where a standard method exists it was run against ours in the same kernel (20 paired seeds on 9 to 16 models, up to 280 on the closest). A standard method that was as good, within the noise and 0.1 in −2 log L, at no more than 10 % extra work was taken. These rows were measured with a plain second try after every rejection; what the second try is now, and what that changed, is in [the next section](#saem-hmc-second-try).

| Question | Standard method | Result | Used |
|----|----|----|----|
| Step size | Dual averaging (Hoffman and Gelman 2014, Algorithm 5; Stan’s constants and first step; target 0.8), over the first half of the exploration, at most 150 transitions, then frozen; with the second try | as good on 18 models, worse on two with one event per subject (below). No chain stays in one place. Up to 8 % more work on most models, 3 % less with 27 effects, but 13 % more with a 0.03 % assay error, 29 % in long runs | fixed step |
|  | the same without the second try | as good, 2 to 28 % less work, but chains stay in long runs: 15 of 480 with the 0.03 % assay error, 4 of 480 with 0.3 % | fixed step |
|  | target 0.65 | sparse data 0.20 \[0.02, 0.41\] worse at 1000 + 1000 iterations | fixed step |
| Trajectory | fixed length, step drawn within ±20 % | equal work; against a random number of steps, our first choice, 0.08 better with occasion effects, elsewhere no difference beyond the noise | standard |
| A chain in a narrow tail | an independence draw from the normal at the mode each iteration (f-SAEM’s kernel) | does not free it: 3 of 40 long fits of the shared-covariate model below end above 0.5, 2 without it | delayed rejection (0 of 40) |
|  | the factor 10 of the same grid, or a third try with a step 25 times smaller | factor 10: 17 % more work on the 11-state ODE and 19 % with 27 effects for the same fits, and 2 chains still stay. Third try: 77 and 101 % | factor 5 |
| Transitions per iteration | six instead of one, on a small model with an `ar1` residual correlation, whose posteriors are skewed (exact covariance up to 5.8 times the curvature’s): one transition leaves a lag-1 autocorrelation of 0.20, the walk’s ten proposals 0.03 | correlation fixed, 120 seeds, mean gap: `rw` 0.038 at 9.3 · 10⁹ instructions, one transition 0.069 at 6.5, six 0.042 at 18.7. So on small skewed problems `rw` at equal iterations can end a few hundredths closer; per unit of work the two are close. With the correlation estimated, 120 seeds: `hmc` − `rw` 0.48 \[−0.12, 1.10\], not established | one |
| Renewal | every iteration (f-SAEM) | 1.5 to 3.6 times the work; 0.13 \[0.02, 0.25\] better with a 0.3 % assay error, no better on eight other models | our rule |
|  | every fifth iteration throughout | 5 to 25 % more work, no difference beyond the noise | our rule |

## The second try

Delayed rejection tries a rejected trajectory again from the same start $x$ with a fifth of the step and five times the steps, and accepts its end $y$ with probability $$\min\Big(1,\; e^{H(x)-H(y)}\,\frac{1-\alpha(y^-)}{1-\alpha(x)}\Big),$$ where $\alpha(x)$ is the acceptance of the first try from $x$ and $y^-$ is $y$ with its momentum reversed (Modi et al., eq. 31). Two things are added to it. Both leave the transition exact.

**It runs only where the step is far too long.** Let the second try run only after a first try with $\alpha(x) < c$. Its end is then accepted with the probability above if $\alpha(y^-) < c$ too, and never otherwise: the flow from $x$ to $y$, $e^{-H(x)}\,\mathbf 1[\alpha(x)<c]\,(1-\alpha(x))$ times that acceptance, is then the same as the flow back. The threshold follows from the cost. A second try takes five times the steps of a first one, and one more first try from its end: the gradients of six first tries. In their place the chain could have made six new first tries, so the second try pays only where a first try is accepted less than once in six, $c = 1/6$. After an ordinary rejection, where the acceptance is 0.85 to 0.9 on average, it hardly ever succeeded and always cost.

**Its steps are halved where the energy asks for it.** A fifth of the step is stable up to about 150 times the curvature at the mode, and far out in the tail of an absorption rate we measured 200 to 340. So the second try is one macro step of Tran, Kleppe and Bou-Rabee: each of its steps is halved 0, 1, 2, 3 or 4 times, and the fewest halvings are taken with which the energy ranges over no more than $\delta$ along the whole trajectory, the start included. Where no number of halvings does, there is no second try. There is none either where fewer halvings would do from $y^-$: the trajectory back would then be a different one. What is left maps $x$ to $y$ and $y^-$ back to $x$ with its momentum reversed, and preserves volume, which is all the acceptance above asks of a trajectory.

**What is from the literature and what is ours.** The macro step, the refusal that makes it reversible and the proof are Tran, Kleppe and Bou-Rabee’s, who use it as the whole transition; WALNUTS uses it within a no-U-turn orbit. Ours are:

- its place, as the second stage of a delayed rejection, so that a posterior the first step fits never pays for it;
- the tolerance $\delta = \ln 6$, the energy error at which a trajectory is accepted once in six: the steps are halved where the plain second try would itself have been one to try again;
- the limit of four halvings, a sixteenth of the fifth, which is stable up to 30,000 times the mode’s curvature;
- the threshold 1/6 and the second try’s length, the quarter turn of the first.

**What it changed** (20 paired seeds on 17 models at 150 + 250 iterations, 60 seeds with a 0.3 % assay error, and the 0.03 % assay at 1000 + 1000; against the plain second try after every rejection):

|  | work | fits | chains in one place for more than 100 iterations, 0.03 % assay, 1000 + 1000 |
|----|----|----|----|
| plain second try after every rejection | 1 | reference | 10 of 480, the longest 848 |
| only after an acceptance below 1/6 | 0.94 (0.84 to 0.99) | none worse by 0.1; sparse data 0.08 \[0.01, 0.15\] | 8 of 480, the longest 803 |
| and its steps halved | 0.95 (0.84 to 1.08) | the same on 13 models, to the last digit: no step is ever halved there. 0.3 % assay 0.04 \[−0.02, 0.10\], 0.03 % 0.00 \[−0.08, 0.09\] and −0.02 \[−0.16, 0.13\] in long runs | none, the longest 9 |

The known cost: with a 0.03 % assay error the halved steps take 5 % more work than the threshold alone at 150 + 250 iterations and 14 % more at 1000 + 1000, where 4.4 % of the transitions halve their steps, at about 24 gradients each. On three models made afterwards to test it (assay errors of 0.1 % and 1 %, and two compartments with a fixed 0.3 %) it was no worse than the plain second try: −0.10 \[−0.37, 0.08\], 0.03 \[−0.14, 0.20\] and 0.00 \[−0.01, 0.00\], at 0.93 to 0.96 of the work.

## Other samplers

Run in the same engine at the same mode and curvature, 20 paired seeds on 16 to 18 models, against the kernel with the plain second try:

- **MALA** (one step of $1.65\,d^{-1/6}$, Roberts and Rosenthal 1998): 0.76 times the work (0.56 to 0.92), but worse on 5 of 16 models (occasion effects 0.13 \[0.08, 0.19\], the 0.3 % and 0.03 % assay 0.34 and 0.56, the 11-state ODE 0.74 \[0.22, 1.24\]), and 34 chains stayed in one place for more than 100 iterations against 1.
- **NUTS** (Stan’s, the step from dual averaging and then frozen): 1.28 times the work (1.04 to 1.50), better on three models (sparse data 0.65) and worse on four (0.03 % assay 0.31 \[0.14, 0.47\]). A tree takes at least three gradients, and on a unit normal its draws of $x^2$ stay correlated at about 0.45, where the quarter turn’s are independent.
- **WALNUTS** (`nuts-rs` 0.19.1, macro step 0.765, tolerance 0.5): 1.63 times the work (1.12 to 2.51) at 3.5 to 14.6 gradients per transition, for the same fits (311 against 312 of 360 within 0.5); it leaves no chain in one place. The macro step alone as the whole transition, without the tree, took 0.93 times the work but was worse with a 0.3 % assay error (0.10 \[0.03, 0.17\], 60 seeds): a refused refinement is a certain rejection, a third of the refined turns there.

## Long runs

On `covmuref_shared_saem` at 1000 + 1000 iterations a single subject’s chain could enter the long narrow tail of its posterior, where volume and absorption fall together, and stay there for hundreds of iterations. The curvature there is 30 times that at the mode and 1 % of the first steps were accepted. The θ followed that chain: 3 of 80 fits ended 0.5 to 1.8 above the best. With the second try none of 80 did (largest gap 0.2). With a fixed assay error of 0.03 % the chains never reached the tail of the absorption rate without it, at any run length, and ω² of KA came out at 0.22 instead of 0.26.

A plain second try does not free every chain. With a fixed assay error of 0.03 % at 1000 + 1000 iterations 10 of 480 chains stayed in one place for more than 100 iterations, the longest for 848: far out in the tail of the absorption rate the curvature is 200 to 340 times the mode’s, and a fifth of the step is still too long. With its steps halved where the energy asks for it ([above](#saem-hmc-second-try)) no chain stays for more than 9. The fits end the same (paired difference −0.02 \[−0.16, 0.13\]).

While a step adapts it depends on the chain’s past, and the draws are not exactly from the posterior. SAEM estimates from them, so the adaptation has to end early: run through a long exploration phase, dual averaging without the second try was 3.2 worse on sparse data; frozen after 150 transitions it is not worse there, with the second try or without. With one event per subject it is worse in short runs (150 + 250, 20 seeds): 0.41 \[0.13, 0.69\] on `tte_gompertz` and 0.58 \[0.46, 0.70\] on `tte_weibull`. While the step adapts the draws spread too little (on a unit normal with one effect their variance is 0.90), and where the data say little about an effect ω² follows them. Learned from 20 transitions the loss is 0.12 \[−0.03, 0.34\] and 0.16 \[0.01, 0.31\]. The fixed step is exact from the first iteration.

## The averaged statistics

Each draw $z$ comes with the gradient $g$ of $U = -\log p(y,z)$. Under the posterior $E[g] = 0$ and, by parts, $E[(z-\hat z)g^\top] = I$. With $n = H^{-1}g$ the statistics $$z - c\,n,\qquad zz^\top + c\left(H^{-1} - \tfrac12\left[n(z+\hat z)^\top + (z+\hat z)n^\top\right]\right)$$ have the means of $z$ and $zz^\top$ for every fixed $\hat z$, $H$ and $c$. On a normal posterior with $c = 1$ neither varies.

| Part | Source |
|----|----|
| The gradient as a control variate | Assaraf and Caffarel 1999 (*Phys. Rev. Lett.* 83:4682); Mira, Solgi and Imparato 2013 (*Stat. Comput.* 23:653), whose quadratic form (section 4) this is, here with the coefficients of the curvature at the mode. We found no earlier use for SAEM’s statistics in a short search |
| Strength $c = d/\overline{\lvert L^\top g\rvert^2}$, one number per subject, at most 1 | The least variance, since $E[x^\top L^\top g] = d$. With $c = 1$ throughout, a draw in a tail much narrower than the mode can take a variance below zero |
| The mean over the subject’s earlier draws | An adaptive control variate: Kim and Henderson 2004 (*Winter Simulation Conference*), first procedure. The literature also takes the strength from a first stage (Mira et al.) or from the same samples (Dellaportas and Kontoyiannis 2012; South and Sutton 2024), which is biased for few samples |
| Ω corrected only while it stays a covariance | Our choice. The corrections are averaged apart, and the averages decide |
| Across a jump, the average over an orbit of the draw on its line | Liu and Sabatti 2000 (*Biometrika* 87:353), generalized Gibbs moves by a group; Tjelmeland 2004 (NTNU preprint), using all the points of such a move, weighted. The orbit, the tabulated line and their use for these statistics are our choice |

Which draws give $c$ was measured. With the present draw among them ω² of one effect came out 7.5 % too large in short runs on sparse data (300 subjects replicated eightfold, 40 seeds). For a $c$ that does not depend on the chain the correction has mean zero. A $c$ learned from the chain’s earlier draws is correlated with the next one, which leaves a bias of the order of one over the number of draws. With all parameters held, over 250 draws, it was at most 0.5 % of any mean, ω² or σ² (sparse data, `tte_gompertz`, occasion effects, a 0.03 % assay error; 100 to 400 seeds), and below a quarter of the Monte Carlo SD that a fit without corrections has. Where the data say little about an effect EM multiplies it: 2.4 % (± 1.0) in that ω². From the exploration’s draws alone it is 1.2 % (± 1.0), but such a $c$ cannot learn: in 1 of 400 fits of `tte_gompertz` a subject’s exploration had missed a steep part of its posterior, and a few draws there took ω² nearly to zero.

### In the exploration

The exploration averages ω² with a constant step $g$ and forgets its draws, but not their noise. Write $u = \ln\omega^2$, $\ell$ for the marginal log-likelihood of $N$ subjects and $v$ for the variance of the relative change that one iteration’s statistic would make. To second order $$E[\Delta u] = g\,\frac{2}{N}\,\ell'(u) - \frac{g^2 v}{2}, \qquad v \propto \frac{1}{N}.$$ $N$ cancels: the noise acts as a penalty on $u$, of the size $g \times$ noise, whatever the number of subjects. A variance that the data say little about drifts to zero, and a far start is slow to come in, since a direction with the share $j$ of the information closes its gap as $e^{-jg}$ per iteration.

A correction that leaves the share $\rho$ of the noise takes that penalty down with it. So the draws are corrected here too, and the step for ω² can be larger. Two things grow with it: the penalty per unit of progress, as $g\rho$, and how far one draw moves ω², as $g\sqrt\rho$. A step of $0.1/\rho$ would keep the first at what plain draws with 0.1 have and let the second grow. With few subjects the likelihood has poorer maxima close by, and a chain that moves further per draw meets them more often. The step is therefore $$g = \min\left(1,\ 0.1/\sqrt\rho\right),$$ with which one draw moves ω² no further than a plain one, and the penalty is $\sqrt\rho$ times that of plain draws.

- **ρ is measured** from how the squares $S$ and their corrections $C$ change from a draw to the next, over all subjects and all earlier draws. The present one is left out, since a step that knows the draw it multiplies is biased.
- **How much of a correction is used.** Far from the solution it can add noise. It is taken with the regression’s share $-\mathrm{Cov}(S,C)/\mathrm{Var}(C)$, between 0 and 1, from the same changes. Then $\rho \le 1$ and the step is never below 0.1. This is the best share for a single draw, which is what counts while draws are forgotten. The averaging needs the best one for the mean of many draws, which is 1 on a normal posterior, and uses the corrections in full. The strength $c$ per subject is not applied to $zz^\top$ here: learned from few draws it would leave noise that the share, learned over all subjects, does not.
- **A block of Ω** has one share and one step, the smallest of its effects’, so that it stays a covariance.
- **The averaging goes on from there:** its step for ω² is the smaller of the exploration’s last one and $k^{-\alpha}$. Where no correction has been measured, with an exploration too short for it or in effects whose statistics stay plain, it starts from 1 as under every other kernel. To do so with a correction would replace Ω by a single draw. On `tte_gompertz` that took ω² from 0.13 to 0.05 in one step, and the falling steps after it left no time to come back.
- **The mode and the curvature follow Ω** between their renewals. With $D$ the change of $\Omega^{-1}$ since the last one, they become $\hat z - (H+D)^{-1}D\hat z$ and $H + D$: exact for the prior’s part, without a solve. With the old ones a falling ω² steepens the gradient, the correction overshoots, and ω² falls further; that took one variance of the 11-state model to zero. Only where every random effect is normal.
- **An `omega(k)` of a mixture’s class and `saem_px`** keep the plain step, and take each correction with its subject’s strength $c$. ρ and the share are those of the effect over all subjects, whatever their class.

**What it does not cure.** A typical value with a random effect moves by the mean of its η, which is in proportion to ω². With few subjects the best ω² can be close to zero, and an ω² that gets there sooner stops the typical value sooner. That is EM’s own slowness, whatever the step for ω². From a start of ω² ten times too low, 900 + 250 iterations on 5 and 8 subjects end 0.4 and 0.8 above the best on average, against 1.2 and 1.7 without corrections in the exploration. A step that is held at 0.1 ends closer there (0.1 and 0.6).

ρ is measured from one draw to the next, so a slow chain looks quieter than it is, and the square root only softens that.

An exploration of a few iterations measures ρ badly. With 25 iterations, of which 20 are the burn-in, 12 subjects from a start ten times too high end 0.08 further from the best than with plain draws in the exploration.

A subject whose likelihood jumps in a random effect takes its [average over four points](#saem-hmc-statistics-scope) here as well.

### A chain in a flat tail

The posterior of a subject can have a long flat tail, which a chain takes some 100 transitions to leave. While it is there, ω² comes out too large. No correction sees this, and the random walk has it too.

- **How to recognise it.** The ω² of two parameters rise together late in the averaging, and another seed ends at a lower −2LL.
- **What to do.** Fit with two or three seeds (`saem_seed`) and keep the fit with the lowest −2LL, scored with [`saem_ofv = imp`](../estimation/saem.llms.md). A longer averaging phase (`n_convergence`) helps in proportion.

What the lowest of several seeds gives, calculated from 240 default fits of `examples/two_cpt_oral_cov.ferx` (30 subjects); the excess is the −2LL above the best fit:

| seeds | mean excess | fits above 0.1 | fits above 0.5 |
|-------|-------------|----------------|----------------|
| 1     | 0.089       | 14.6 %         | 4.2 %          |
| 2     | 0.019       | 2.1 %          | 0.2 %          |
| 3     | 0.012       | 0.3 %          | 0.0 %          |

Two seeds that agree are no proof: both can miss the same region. It matters most before a likelihood-ratio test, where an excess of 1 or 2 can change the answer.

In `examples/two_cpt_oral_cov.ferx` three of 30 subjects were caught there, with the volume and the absorption rate falling together. Their tails hold 2 to 20 % of the probability. With all parameters held, 1 to 4 % of the chains of such a subject spend more than half of 250 iterations in it. Of 140 default fits 18 ended more than 0.1 above the best and 3 more than 1, the largest 2.1; the two that were traced had such chains. Longer trajectories and an added independence draw did not cure it.

### Which models

All that the kernel serves, by the same formulas:

- *Mixtures:* given the class a subject is in, its draw comes from that class’s posterior, so the gradient, the mode and the curvature are the class’s.
- *Random effects of other distributions:* the identities need only that the density has a gradient and vanishes at the ends of its support. The draws’ part in θ, Ω of the normal effects and σ is corrected. A density’s own ω and shape keep their plain step: correcting it brought a fit 0.01 to 0.02 closer, for up to 60 % more work.
- *`iiv_on_ruv`:* the mean that moves from the random effect into σ at each iteration is the corrected one.
- *`saem_px`:* the slope in the scale of η is $\sum_i z_{ij}(g_{ij} - z_{ij}/\omega_j^2)$, corrected with $E[z_jg_j] = 1$ and the correction of $z_j^2$.

**Where the likelihood jumps.** A condition on a random effect, a `floor`, or a bolus whose lag carries one makes $U$ a step, and $E[g_j] = 0$ fails in such an effect $j$ by the step’s height times the density there. Its part of the draw is then averaged in place of differentiated. Let $q$ be the density of the posterior along coordinate $j$ through the mode, tabulated at 48 points when the mode is renewed and tilted by the slope $\sum_{l \ne j} H_{jl}(z_l - \hat z_l)$ the other coordinates give, and $u = F_q(z_j)$. The maps $u \to 1-u$, $u + \tfrac12$, $\tfrac12 - u$ (mod 1) form with the identity a group that preserves the uniform, so for the four points $x_k = F_q^{-1}(u_k)$, each weighted by $w_k = p(x_k)\,q(z_j)\,/\,(p(z_j)\,q(x_k))$,

$$\bar t = \frac{\sum_k w_k\, t(x_k)}{\sum_k w_k}$$

has the posterior mean of $t(z_j)$, whatever jumps $p$ has, provided $p$ lives where $q$ does. With $C[t] = \bar t - t(z_j)$, $-C[z_j]/v$ takes the place of $g_j$ and $1/v$ that of $H_{jj}$, $v$ the variance of $q$, and $1 - C[z_j^2]/v + \bar z_j\, C[z_j]/v$ that of $z_j g_j$: without a jump these are the gradient and the curvature. σ takes the average of its score over the orbit, $C[S]$, alone; over several jumping effects, the mean of theirs. A draw outside the table is not moved. A point with a value and no gradient takes its weight: only values are needed there. The cost per jumping effect and subject is three solves a draw and 48 for a table, so it grows with the number of effects that can move a jump; a subject without a jump costs what it did.

$J$, the effects with a jump, is read off the model’s text, on the safe side. An effect is in it if a condition, `floor`, `ceil` or `round` reads it, directly or through other parameters, or, for a subject with a bolus, if a lag does. Where a condition reads something ferx cannot tie to single effects (a model state, `TAD`, a comparison outside an `if`, any `mod`), every effect is in $J$. Where a block reads `TAD` or `TAFD`, which restart when a lagged dose arrives, a lag counts for every subject. A lag on a dose that is absorbed first only bends the likelihood and is still counted; the average is exact there too. Steps made by arithmetic, such as `ETA / abs(ETA)`, are not seen.

On three simulated models with a jump (20 seeds, 150 + 250 iterations), the gap in $-2\log L$ to the best fit found went from .287 to .135 (a lagged bolus), from .283 to .235 (a condition in the scale) and from .166 to .149 (a second lag model, within noise) against the earlier correction along the other effects alone, at 1.12 to 1.21 times the work. Where the data say little about an ω² (the lag’s in the second model, along which $-2\log L$ changes by about 0.1 over a factor of four), its value after a run of this length says little about the method.

### The move across a jump

A trajectory does not see a step. It crosses where the step happens to let it, and a chain can stay on one side for hundreds of iterations. The same four points also move the chain: from $z$ it goes to the point $gz$ of its orbit, $z$ itself among them, with the probability $$P(z \to gz) = \frac{w(gz)}{\sum_h w(hz)},\qquad w = \frac{p}{q},$$ $p$ the posterior. This leaves $p$ exact, for every $q$:

1.  The maps $u$, $1-u$, $u+\tfrac12$, $\tfrac12-u$ (mod 1) form a group, so all four points have the same orbit and the same sum.
2.  They are shifts and reflections of the circle and keep $du = q\,ds$. The other effects stay, and with them the table and its tilt.
3.  With respect to $du$ the density of $p$ is $w$. The flow from $z$ to $gz$ is then $w(z)\,w(gz)/\sum_h w(hz)$, the same in both directions: detailed balance.

This is the generalized Gibbs step of Liu and Sabatti (2000, *Biometrika* 87:353) for a finite group. The same weights, and the use of the whole orbit, are in Neklyudov and Welling (2021, *Orbital MCMC*, arXiv 2010.08047, equation 16), whose orbit is the iterates of one map. **Ours** is the group: four maps, each its own inverse, of the quantiles of a density tabulated along the jumping effect. The conditions, and how the code keeps them:

- The table is made at the mode, before the draws it serves. $q$ is continuous and positive inside it, and a draw outside does not move. A subject without a mode has its table made at the chain’s state, as the kernel has its scale there: that happens in the exploration only, whose iterations are then not exact.
- The table may be old: any $q$ is exact, a poor one only moves less often. The tables are made anew each time the iterations of the phase have doubled. That is our own choice: their number grows with the logarithm of the run only, and a poor table costs moves, never exactness. It comes to 9 times at the defaults, instead of at each of the 44 renewals.
- All four weights are of the full posterior, prior included, at the parameters the draw was made with. They are taken relative to the largest, so none is lost however large it is.
- The choice has its own random number. Of several jumping effects one moves per iteration, in a fixed rotation: each step leaves $p$ exact, so their sequence does.
- The statistics are the average over the orbit and are taken before the move. The M-step then shifts the draw and the point it goes to by the same amount, and `saem_px` scales both.

The points are already there for the average, so in the averaging phase the move costs nothing more. In the exploration they are new work, three solves per jumping effect and iteration.

**Measured** at 150 + 250 iterations over 20 paired seeds, with new tables at every renewal (with the present schedule no difference over ten seeds per model, intervals of up to ±.08), mean gap in $-2\log L$ to the best fit found: .351 → .143 and .143 → .098 on two models with a lagged bolus, .176 → .082 on one as an ODE. With an `if` on a random effect there is no measurable difference (.218 → .234 over 40 seeds, 95 % interval of the difference −.049 to .080). The work is 2 to 6 % more: the points in the exploration, and a new solve for a chain that has moved. The move goes along one effect at a time: two that would have to jump together are not helped. The draws of the conditional distributions after the fit do not use it.

**Where the statistics stay plain.** A subject the random walk serves, which includes every model with a density that does not vanish at the edge of its support (`uniform`, `arcsine`, `loguniform`, `pareto`, `gpd`). A model with a density cut by `truncated`, which HMC serves. And a subject whose draw once came without a gradient, from then on: leaving out just those draws would be a choice by where the chain is. With an additive effect, `CL = TVCL + ETA_CL` or `CL = TVCL * (1 + ETA_CL)`, the posterior ends where the parameter reaches zero, which is not seen as a jump. By quadrature on a one-compartment subject $E[g]$ is then off by at most 0.004 posterior SD where the SD of the random effect is a third of the typical value, and by up to 0.045 where it is half.

### σ, for every residual error

σ has no average that all of them share, so its statistic is the score of the data in the variance, $S = \partial U/\partial\sigma^2$, and $$S - c\left(b^\top n + \tfrac12(z-\hat z)^\top A\,n - \tfrac12\mathrm{tr}(AH^{-1})\right)$$ has the mean of $S$ for every fixed $b$ and $A$. The slope and the curvature of $S$ at the mode leave the least variance, and they are what $\nabla U$ and $H$ change by with $\sigma^2$, so nothing depends on which residual error it is. In the averaging phase σ takes one Fisher scoring step per iteration on this score, in the variances and within the bounds, with SAEM’s step size. A step is halved until the draws’ own objective, corrected in the same way, does not rise. That is a safeguard and not part of the estimate: the information is that of independent rows, which is far off for strongly correlated errors, and with a correlation of 0.95 the first steps without it took σ to its floor. A σ that no row has keeps its value. Censored rows count in the information as observed ones, so with many of them the step is short: with 69 % censored (M3) and σ started ten times too high, fits at the default length ended up to 0.34 further from the best in −2 log L than with the step it replaces, and closer from an ordinary start. The step is linear in the draws, so the steps average; the maximizer of each iteration’s draw, which it replaces, is not. For one σ of an additive or proportional error it is the average of the mean squared residuals. By quadrature over posteriors that are not normal the mean of $S$ is kept to $10^{-6}$ SD and 6 to 49 % of its variance is left, for additive, proportional, combined, log-transformed, censored (M3), θ-dependent, correlated and serially correlated errors, a random effect on σ and two endpoints.

## A θ without a random effect

Write $\kappa$ for such θ (on the scale they are estimated on), $\bar\kappa$ for their current value and $\ell_i(\eta,\kappa) = \log p(y_i,\eta;\kappa)$.

**Augmentation.** For any matrix $A_i$ that depends on the current parameters and the data only, define $u_i$ by $\eta_i = u_i + A_i(\kappa-\bar\kappa)$ and take $u_i$ as the missing data. The map from $u_i$ to $\eta_i$ is a translation, with Jacobian one, so $$\int p(y_i,\,u + A_i(\kappa-\bar\kappa);\,\kappa)\,du = \int p(y_i,\eta;\kappa)\,d\eta = p(y_i;\kappa)\quad\text{for every } A_i .$$ EM with $u$ held in the M-step is therefore EM on the same likelihood: it never lowers it and has the same stationary points. In van Dyk and Meng’s terms $A_i$ is a working parameter: the complete data identify it, the observed data do not.

**Choice of** $A$. At $\bar\kappa$ the complete-data score is $s_i = \partial_\kappa\ell_i + A_i^\top\partial_\eta\ell_i$. The second term has posterior mean zero. With $H$ the blocks of the expected $-\nabla^2\ell_i$ (FOCEI’s expected information, $J^\top R^{-1}J + \tfrac12\,\mathrm{tr}(R^{-1}\partial R\,R^{-1}\partial R)$ over $(\eta,\kappa)$, whatever the residual model; censored rows by their own curvature, event, count and Markov terms by their exact Hessian), the complete-data information is $$I_i(A) = H_{\kappa\kappa} + A^\top H_{\eta\kappa} + H_{\kappa\eta}A + A^\top H_{\eta\eta}A = I_i(A^*) + (A-A^*)^\top H_{\eta\eta}(A-A^*),\qquad A^* = -H_{\eta\eta}^{-1}H_{\eta\kappa}.$$ $H_{\eta\eta}$ is positive definite, so $A^*$ gives the smallest information of all $A$, $H_{\kappa\kappa} - H_{\kappa\eta}H_{\eta\eta}^{-1}H_{\eta\kappa}$. EM’s error shrinks per iteration by $I - I_\text{obs}I(A)^{-1}$ (Dempster, Laird and Rubin 1977), so the smallest information is the fastest EM. Taken at the mode, $A^* = d\hat\eta_i/d\kappa$. In a linear model with normal errors $I(A^*)$ is the observed information: one step reaches the optimum and the score has no Monte Carlo noise.

**Relatives.** PX-EM (Liu, Rubin and Wu 1998; here through van Dyk 2000, §2.2) estimates the working parameter in every M-step instead of fixing it at its best value, which needs an M-step in closed form. Interweaving (Yu and Meng 2011) lets one draw of the missing data serve two augmentations in turn, for one parameter in their component-wise form. Here one draw serves $\kappa$ with $u$ held, and then μ, Ω and σ with the moved η held. Their theorems are for Gibbs samplers; for SAEM only the stationary points above are claimed.

**A safe step.** The step is $d = (G + \mu\,\mathrm{diag}\,G)^{-1}\sum_i s_i$ times the Robbins-Monro step, with $G = \sum_i I_i(A^*)$ and Marquardt’s (1963) damping $\mu$, zero at first. $G$ is positive semidefinite, so $d$ increases the complete-data log-likelihood to first order for every $\mu \ge 0$. That holds for normal data; the exact curvature of an event, count or Markov term can be negative in a θ, which is then left to the plain M-step. The step is taken only if that log-likelihood does not fall at the moved draws; else $\mu$ grows tenfold. The zeros of the recursion do not depend on $G$ or $\mu$. Directions the data say nothing about are left alone. `mstep_damping` caps the Robbins-Monro step of exploration. With `mstep_solver = score_sa` the joint step goes first and keeps the θ it has a gain for; that solver takes one Newton step in σ and the other θ.

**No joint step where the likelihood jumps.** The score is a gradient. Where the likelihood jumps in a random effect (a lag that moves a bolus past an observation, a condition), $\partial_\eta\ell_i$ no longer has posterior mean zero, and a θ that moves the jump adds a term no gradient holds. A model where a random effect can move a jump takes no joint step: its θ move in the plain M-step.

**Where a gradient is missing.** $A_i$ may be any matrix fixed before the draw, so a chain the engine has no gradient for at its draw takes $A_i = 0$: it keeps its $\eta$, enters the score with $\partial_\kappa\ell_i$ alone and adds nothing to $G$, as a subject without a response does. If its score in θ is missing too, the sum has no value and the step is not taken in that iteration; the fit says in how many, and names the θ that then moved by the plain M-step. In the E-step such a subject takes the random walk for that iteration. The walk’s step scales, the mixing warning and `saem_mh_accept_tail` are about the iterations the walk made, and no others.
