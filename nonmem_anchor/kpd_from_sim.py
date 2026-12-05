#!/usr/bin/env python3
"""Turn NONMEM's `$SIMULATION` tables into the K-PD anchor datasets (#2970). Pure stdlib.

Reads `<name>_sim.tab` (written by `<name>_sim.ctl`, no header, the template's columns
in order) and writes `<name>.csv`, which both NONMEM (`<name>.ctl`) and ferx fit.
"""
COLS = ["ID", "TIME", "AMT", "CMT", "EVID", "MDV", "DV"]
INTS = {"ID", "CMT", "EVID", "MDV"}

for name in ("kpd_linear", "kpd_nonlinear_idr"):
    with open(f"{name}_sim.tab") as f, open(f"{name}.csv", "w") as out:
        out.write(",".join(COLS) + "\n")
        for line in f:
            vals = [float(x) for x in line.split()]
            if len(vals) != len(COLS):
                continue
            cells = []
            for col, v in zip(COLS, vals):
                if col in INTS:
                    cells.append(str(int(round(v))))
                elif col in ("TIME", "AMT"):
                    cells.append(f"{v:g}")
                else:
                    # A dose row's DV is not data; keep it a clean 0.
                    cells.append("0" if v == 0.0 else f"{v:.6f}")
            out.write(",".join(cells) + "\n")
