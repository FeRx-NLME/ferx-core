"""Datasets of the #3423 dense-grid anchor (`derived_dense_grid.ctl`).

Six subjects of the #3423 plan's sparse q12h design (100 mg at 0-48 h, two samples per
interval; DVs simulated by the plan's probe), with WT = 70 before the t = 30 sample and 100
from it (the record before it, the t = 25 sample, reads WT = 70 itself, so a readout in
(25, 30] under the previous record instead of the governing one differs). Writes:

* `derived_dense_grid.csv` - NONMEM: the records plus an EVID=2 row every 0.5 h on 0-60 h.
  A grid row carries the WT of the next record (NOCB), so it repeats the parameters NONMEM
  already propagates that interval with and changes nothing; its IPRED is the model's
  between records. A grid row at a dose time sorts after the dose (the post-dose level).
* `derived_dense_grid_ferx.csv` - ferx: the records only (CMT 2 on observations, central, as
  in the NONMEM file; #3621).
  ferx reads the grid itself, as `[derived]` readouts.
* `derived_dense_formc.csv` - NONMEM, for the #3442 Form C anchor (`derived_dense_formc.ctl`):
  `derived_dense_grid.csv` plus a grid row ahead of each dose (the pre-dose level). The Form C
  output reads the depot amount, which jumps at a dose, and an `integral` window ends on the
  left limit there.

Run from `nonmem_anchor/`: `python3 derived_dense_grid_gen.py`.
"""

OBS = [1.5, 11.5, 14.0, 23.5, 25.0, 30.0, 37.0, 47.5, 49.0, 55.0, 59.5]
DVS = [
    [2.45282, 1.05968, 3.72919, 1.35173, 3.04368, 2.94691, 3.63339, 1.69377, 3.28944, 2.64036, 1.59929],
    [4.36647, 2.50458, 5.74426, 4.17448, 6.41116, 6.46105, 6.61025, 4.72843, 7.91468, 6.63151, 4.84615],
    [3.6268, 2.336, 6.2331, 3.30295, 5.94512, 5.81334, 5.6061, 3.84177, 6.12716, 6.71708, 4.05705],
    [2.567, 1.60106, 4.17702, 1.99233, 3.57712, 3.37641, 4.72819, 2.30194, 3.68326, 2.83669, 1.99453],
    [3.16032, 1.4433, 5.22638, 1.60995, 3.81855, 3.15274, 4.82392, 1.49242, 4.44397, 2.76876, 1.75596],
    [4.28271, 2.08594, 5.54056, 2.31253, 6.06179, 3.28845, 5.98454, 2.73222, 5.36031, 4.30718, 2.56279],
]
DOSES = [0.0, 12.0, 24.0, 36.0, 48.0]


def wt(t):
    return 70 if t < 30.0 else 100


def records(sid):
    # (time, order, row) - order puts a dose ahead of a grid row ahead of a sample at one time.
    rows = [(t, 0, f"{sid},{t:g},.,1,100,1,1,{wt(t)}") for t in DOSES]
    rows += [(t, 2, f"{sid},{t:g},{dv},0,.,{{cmt}},0,{wt(t)}") for t, dv in zip(OBS, DVS[sid - 1])]
    return rows


def write(path, grid, obs_cmt, predose=False):
    out = ["ID,TIME,DV,EVID,AMT,CMT,MDV,WT"]
    for sid in range(1, 7):
        rows = records(sid)
        if grid:
            times = sorted({t for t, _, _ in rows})
            for k in range(0, 121):
                t = 0.5 * k
                nxt = next((r for r in times if r >= t), times[-1])  # NOCB
                rows.append((t, 1, f"{sid},{t:g},.,2,.,2,1,{wt(nxt)}"))
            if predose:
                rows += [(t, -1, f"{sid},{t:g},.,2,.,2,1,{wt(t)}") for t in DOSES]
        rows.sort(key=lambda r: (r[0], r[1]))
        out += [r[2].format(cmt=obs_cmt) for r in rows]
    open(path, "w").write("\n".join(out) + "\n")


write("derived_dense_grid.csv", grid=True, obs_cmt=2)
write("derived_dense_grid_ferx.csv", grid=False, obs_cmt=2)
write("derived_dense_formc.csv", grid=True, obs_cmt=2, predose=True)
