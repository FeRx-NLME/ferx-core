"""Datasets of the #3443 dense-grid anchor on two observed compartments (`derived_dense_cmt.ctl`).

Six subjects, 100 mg orally q12h at 0-48 h into a depot that feeds a parent (CMT 2), which
forms a metabolite (CMT 3). Samples at the #3423 sparse times alternate between the parent
and the metabolite: the sample at `OBS[k]` is on CMT `2 + k % 2`. WT = 70 before the t = 30
sample and 100 from it, on the parent's clearance. DVs are simulated here (closed form at
fixed per-subject parameters, deterministic proportional noise); they are data, not an oracle.
Writes:

* `derived_dense_cmt.csv` - NONMEM: the records plus, for each of CMT 2 and CMT 3, an EVID=2
  row every 0.5 h on 0-60 h (every sample time is on that grid). A grid row carries the WT of
  the next record (NOCB), so it changes nothing NONMEM propagates; its IPRED is the model's
  readout of that compartment between records. A grid row at a dose time sorts after the dose.
* `derived_dense_cmt_ferx.csv` - ferx: the records only. ferx reads each compartment's grid
  itself, as `[derived]` readouts with `cmt = 2` / `cmt = 3`.

Run from `nonmem_anchor/`: `python3 derived_dense_cmt_gen.py`.
"""

import math
import random

OBS = [1.5, 11.5, 14.0, 23.5, 25.0, 30.0, 37.0, 47.5, 49.0, 55.0, 59.5]
DOSES = [0.0, 12.0, 24.0, 36.0, 48.0]
# Per-subject simulation parameters (CL, V, KA, CLM, VM); clearance at WT = 70.
SIM = [
    (1.7, 19.0, 1.1, 1.0, 10.0),
    (2.4, 21.0, 0.8, 1.2, 9.0),
    (2.0, 18.0, 1.3, 0.8, 11.0),
    (1.5, 22.0, 0.9, 1.1, 10.5),
    (2.8, 20.0, 1.0, 0.9, 9.5),
    (2.2, 23.0, 1.2, 1.0, 10.0),
]


def wt(t):
    return 70 if t < 30.0 else 100


def conc(p, t, cmt):
    """Superposed closed form of depot -> parent -> metabolite at time t (WT = 70 throughout)."""
    cl, v, ka, clm, vm = p
    k, km = cl / v, clm / vm
    a = 0.0
    for d in DOSES:
        s = t - d
        if s < 0:
            continue
        ea, ek, em = math.exp(-ka * s), math.exp(-k * s), math.exp(-km * s)
        if cmt == 2:
            a += 100 * ka / (ka - k) * (ek - ea)
        else:
            a += 100 * ka * k * (
                ea / ((k - ka) * (km - ka)) + ek / ((ka - k) * (km - k)) + em / ((ka - km) * (k - km))
            )
    return a / (v if cmt == 2 else vm)


def records(sid, rng):
    p = SIM[sid - 1]
    # (time, order, row) - a dose ahead of a grid row ahead of a sample at one time.
    rows = [(t, 0, f"{sid},{t:g},.,1,100,1,1,{wt(t)}") for t in DOSES]
    for k, t in enumerate(OBS):
        cmt = 2 + k % 2
        dv = conc(p, t, cmt) * (1 + 0.1 * rng.gauss(0, 1))
        rows.append((t, 3, f"{sid},{t:g},{dv:.6g},0,.,{cmt},0,{wt(t)}"))
    return rows


def write(path, grid):
    rng = random.Random(3443)
    out = ["ID,TIME,DV,EVID,AMT,CMT,MDV,WT"]
    for sid in range(1, 7):
        rows = records(sid, rng)
        if grid:
            times = sorted({t for t, _, _ in rows})
            for cmt in (2, 3):
                for k in range(0, 121):
                    t = 0.5 * k
                    nxt = next((r for r in times if r >= t), times[-1])  # NOCB
                    rows.append((t, 1, f"{sid},{t:g},.,2,.,{cmt},1,{wt(nxt)}"))
        rows.sort(key=lambda r: (r[0], r[1]))
        out += [r[2] for r in rows]
    open(path, "w").write("\n".join(out) + "\n")


write("derived_dense_cmt.csv", grid=True)
write("derived_dense_cmt_ferx.csv", grid=False)
