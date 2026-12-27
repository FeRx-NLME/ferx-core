# How a FOCEI fit scales with cores (#3740)

**Question.** How much of a fit's time does not shrink when cores are added, and does a change reduce it?

**Fixture.** Nine models, one folder each:

- `model.ferx`: FOCEI with a covariance step. The ODE models use `ode_reltol = 1e-6`.
- `data.csv`: the data, simulated with ferx from the same model at other parameter values.
- `default.ctl` and `fast.ctl`: the same model for NONMEM, with `METHOD=1 INTERACTION`, and with `FAST` and MU referencing added.

`run.py` also times `lin1_large`: `lin1` with its 500 subjects repeated ten times under new IDs. It writes that dataset to a temporary folder.

```bash
cargo build --release -p ferx-cli
python3 bench/core_scaling_3740/run.py                               # everything, 1 4 8 16 cores
python3 bench/core_scaling_3740/run.py --models lin1 mm2_3eta --cores 8 16
```

Run it on a quiet machine.

## Results

`main` at a5581a0c7, Linux arm64 container on an 18-core Apple M5 Pro, 2026-12-27. Estimation plus covariance step in seconds, median of three runs.

| Folder | Model | Subjects | 1 core | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| `lin1` | 1-cpt oral, closed form, 3 ETAs | 500 | 0.29 | 0.09 | 0.08 | 0.12 |
| `lin2` | 2-cpt oral, closed form, 3 ETAs | 500 | 0.41 | 0.13 | 0.10 | 0.14 |
| `mm1_2eta` | 1-cpt oral, Michaelis-Menten, ODE, 2 ETAs | 50 | 0.62 | 0.19 | 0.14 | 0.14 |
| `mm1_3eta` | 1-cpt oral, Michaelis-Menten, ODE, 3 ETAs | 50 | 0.72 | 0.22 | 0.16 | 0.16 |
| `mm2_3eta` | 2-cpt oral, Michaelis-Menten, ODE, 3 ETAs | 50 | 1.10 | 0.34 | 0.25 | 0.23 |
| `mm2_4eta` | 2-cpt oral, Michaelis-Menten, ODE, 4 ETAs | 50 | 1.57 | 0.49 | 0.35 | 0.32 |
| `mm3_3eta` | 3-cpt oral, Michaelis-Menten, ODE, 3 ETAs | 50 | 2.15 | 0.66 | 0.48 | 0.46 |
| `mm3_4eta` | 3-cpt oral, Michaelis-Menten, ODE, 4 ETAs | 50 | 3.74 | 1.12 | 0.75 | 0.67 |
| `tmdd_qss` | target-mediated disposition (QSS), ODE, 3 ETAs | 200 | 5.20 | 1.51 | 0.89 | 0.66 |
| `lin1_large` | `lin1` × 10 | 5,000 | 2.73 | 0.82 | 0.53 | 0.43 |

The two closed-form models with 500 subjects are slower on 16 cores than on 8.

## NONMEM control streams

Written for NONMEM 7.6.0. To run one, start it in the model's folder:

```bash
nmfe76 default.ctl default.lst
```

The control streams and data were written for this benchmark. NONMEM listings and logs are not committed (`AGENTS.md`, "Third-party output, text and data").
