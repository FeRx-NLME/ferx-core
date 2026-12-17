"""Datasets of the #3441 dense-grid `[initial_conditions]` anchor (`derived_dense_init.ctl`).

Six subjects of the #3423 sparse q12h design (100 mg at 0-48 h, DVs of `derived_dense_grid_gen.py`),
each with a baseline concentration CONC0 (central amount `A_0(2) = CONC0 * V`, laid down at the
first record, t = 0). The t = 36 dose is `EVID=4`: it empties the system and re-lays `A_0`.
Covariates are static (the init pass decays under its lay-down record's parameters; a
time-varying CL is not this anchor's question). Writes:

* `derived_dense_init.csv` - NONMEM: the records plus an EVID=2 row every 0.5 h on 0-60 h. At a
  dose time there are two grid rows, one before the dose (the left limit, ferx's `Before` side)
  and one after it (`After`). Away from a reset the two are equal (an oral dose lands in the
  depot); at the t = 36 reset the first reads the residue plus the old `A_0` decayed over 36 h,
  the second the fresh `A_0`.
* `derived_dense_init_ferx.csv` - ferx: the records only (CMT 2 on observations, central, as
  in the NONMEM file; #3621).

Run from `nonmem_anchor/`: `python3 derived_dense_init_gen.py`.
"""


# Reuse the #3423 design without re-running its writer: read its constants by parsing.
src = open("derived_dense_grid_gen.py").read().split("\ndef ")[0]
ns = {}
exec(src, ns)
OBS, DVS, DOSES = ns["OBS"], ns["DVS"], ns["DOSES"]
CONC0 = [2.0, 3.5, 1.2, 4.0, 2.8, 0.6]
RESET = 36.0


def records(sid):
    # (time, order, row) - a grid row "before" (0) sorts ahead of the dose (1), then the grid
    # row "after" (2), then a sample (3).
    c = CONC0[sid - 1]
    rows = [(t, 1, f"{sid},{t:g},.,{4 if t == RESET else 1},100,1,1,{c}") for t in DOSES]
    rows += [(t, 3, f"{sid},{t:g},{dv},0,.,{{cmt}},0,{c}") for t, dv in zip(OBS, DVS[sid - 1])]
    return rows


def write(path, grid, obs_cmt):
    out = ["ID,TIME,DV,EVID,AMT,CMT,MDV,CONC0"]
    for sid in range(1, 7):
        c = CONC0[sid - 1]
        rows = records(sid)
        if grid:
            for k in range(0, 121):
                t = 0.5 * k
                sides = (0, 2) if t in DOSES and t > 0 else (2,)
                rows += [(t, o, f"{sid},{t:g},.,2,.,2,1,{c}") for o in sides]
        rows.sort(key=lambda r: (r[0], r[1]))
        out += [r[2].format(cmt=obs_cmt) for r in rows]
    open(path, "w").write("\n".join(out) + "\n")


write("derived_dense_init.csv", grid=True, obs_cmt=2)
write("derived_dense_init_ferx.csv", grid=False, obs_cmt=2)
