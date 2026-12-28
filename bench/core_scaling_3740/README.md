# How a FOCEI fit scales with cores (#3740)

**Question.** How much of a fit's time does not shrink when cores are added, and does a change reduce it?

**Fixture.** Nine models, one folder each:

- `model.ferx`: FOCEI with a covariance step. The ODE models use `ode_reltol = 1e-6`.
- `data.csv`: the data, simulated with ferx from the same model (see "Data").
- `default.ctl` and `fast.ctl`: the same model for NONMEM, with `METHOD=1 INTERACTION`, and with `FAST` and MU referencing added.

`run.py` also times `lin1_large`: `lin1` with its 500 subjects repeated ten times under new IDs. It writes that dataset to a temporary folder.

```bash
cargo build --release -p ferx-cli
python3 bench/core_scaling_3740/run.py                               # everything, 1 4 8 16 cores
python3 bench/core_scaling_3740/run.py --models lin1 mm2_3eta --cores 8 16
```

Run it on a quiet machine. The script stops with an error when a fit fails, does not converge, has no covariance step, or gives another objective function value (OFV) than the other runs of that model.

## Data

Every subject gets one dose at time 0 and is sampled at the same times.

| Folders | Doses | Subjects per dose |
|---|---|---|
| `lin1`, `lin2` | 100 | 500 |
| `mm*` | 50, 200, 600 | 17, 17, 16 |
| `tmdd_qss` | 30, 100, 300, 1000 | 50 |

Each dose group is its own `ferx --simulate` run, with seed 100 for the lowest dose, 101 for the next, and so on. The starting values in `model.ferx` are the simulated values multiplied by:

- thetas: 1.5 and 0.7 in turn, starting with 1.5;
- omegas (variances): 2;
- the residual standard deviation: 1.5.

The ODE data were simulated without the `ode_reltol` and `ode_abstol` lines of `model.ferx`. With those lines the values differ by at most 0.03%.

ferx does not simulate values below 0.001. In `lin1`, 42 of the 5,000 observations have that value; the other datasets have none.

## Results

`main` at a5581a0c7, Linux arm64 container on an 18-core Apple M5 Pro, 2026-12-27. Estimation plus covariance step in seconds, median of three runs.

| Folder | Model | Subjects | 1 core | 4 | 8 | 16 | OFV |
|---|---|---|---|---|---|---|---|
| `lin1` | 1-cpt oral, closed form, 3 ETAs | 500 | 0.29 | 0.09 | 0.08 | 0.12 | -17812.645 |
| `lin2` | 2-cpt oral, closed form, 3 ETAs | 500 | 0.41 | 0.13 | 0.10 | 0.14 | -20100.579 |
| `mm1_2eta` | 1-cpt oral, Michaelis-Menten, ODE, 2 ETAs | 50 | 0.62 | 0.19 | 0.14 | 0.14 | 751.665 |
| `mm1_3eta` | 1-cpt oral, Michaelis-Menten, ODE, 3 ETAs | 50 | 0.72 | 0.22 | 0.16 | 0.16 | 874.288 |
| `mm2_3eta` | 2-cpt oral, Michaelis-Menten, ODE, 3 ETAs | 50 | 1.10 | 0.34 | 0.25 | 0.23 | 426.449 |
| `mm2_4eta` | 2-cpt oral, Michaelis-Menten, ODE, 4 ETAs | 50 | 1.57 | 0.49 | 0.35 | 0.32 | 418.045 |
| `mm3_3eta` | 3-cpt oral, Michaelis-Menten, ODE, 3 ETAs | 50 | 2.15 | 0.66 | 0.48 | 0.46 | 210.299 |
| `mm3_4eta` | 3-cpt oral, Michaelis-Menten, ODE, 4 ETAs | 50 | 3.74 | 1.12 | 0.75 | 0.67 | 212.401 |
| `tmdd_qss` | target-mediated disposition (QSS), ODE, 3 ETAs | 200 | 5.20 | 1.51 | 0.89 | 0.66 | 4048.771 |
| `lin1_large` | `lin1` × 10 | 5,000 | 2.73 | 0.82 | 0.53 | 0.43 | -178126.449 |

In this container, the two closed-form models with 500 subjects are slower on 16 cores than on 8. Run directly on the same Mac, they are not: 0.07 s on 8 cores and 0.06 s on 16 for `lin1`, 0.09 s and 0.08 s for `lin2` (median of seven runs).

Three fits converge with a parameter that the data do not determine:

- `mm3_3eta` and `mm3_4eta`: `TVV3` ends at its upper bound of 3000.
- `mm2_4eta` and `mm3_4eta`: the variance of `ETA_KM` goes to almost zero (6e-6).

## NONMEM control streams

Written for NONMEM 7.6.0. To run one, start it in the model's folder:

```bash
nmfe76 default.ctl default.lst
```

The control streams and data were written for this benchmark. NONMEM listings and logs are not committed (`AGENTS.md`, "Third-party output, text and data").
