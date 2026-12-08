#!/usr/bin/env python3
"""Dosing/sampling templates for the K-PD anchors (#2970). Pure stdlib, no randomness.

Writes the event skeletons, with DV = 0, that NONMEM's own `$SIMULATION` fills in:

- `kpd_linear_template.csv` -> `kpd_linear_sim.ctl` (ADVAN1, linear K-PD, direct Emax)
- `kpd_nonlinear_idr_template.csv` -> `kpd_nonlinear_idr_sim.ctl` (ADVAN13,
  Michaelis-Menten virtual compartment driving an indirect-response model)

`kpd_from_sim.py` turns each simulation table into the fitted dataset.

Design, both anchors: 36 subjects in three dose groups (10, 30 and 100 mg, 12
subjects each), two IV boluses into the virtual compartment (CMT 1), and response
samples that never coincide with a dose time. The second dose lands on a residual
amount (in every group for the linear anchor; in the 30 and 100 mg groups for the
nonlinear one, whose elimination is near zero-order), so neither side of the second
dose event is degenerate. The nonlinear anchor's response starts at its baseline
R(0) = KIN/KOUT, not at zero.
"""

DOSES = [10.0, 30.0, 100.0]
PER_GROUP = 12

DESIGNS = {
    # name: (dose times, observation times, observation CMT)
    "kpd_linear": ([0.0, 12.0], [1, 2, 4, 8, 11.5, 13, 16, 24, 36, 48], 1),
    "kpd_nonlinear_idr": (
        [0.0, 24.0],
        [2, 4, 8, 12, 23, 26, 30, 36, 48, 72, 96, 120, 168, 240],
        2,
    ),
}

for name, (dose_times, obs_times, obs_cmt) in DESIGNS.items():
    with open(f"{name}_template.csv", "w") as f:
        f.write("ID,TIME,AMT,CMT,EVID,MDV,DV\n")
        sid = 0
        for amt in DOSES:
            for _ in range(PER_GROUP):
                sid += 1
                events = [(t, f"{amt:g}", 1, 1, 1) for t in dose_times]
                events += [(t, "0", obs_cmt, 0, 0) for t in obs_times]
                events.sort(key=lambda e: e[0])
                for t, a, cmt, evid, mdv in events:
                    f.write(f"{sid},{t:g},{a},{cmt},{evid},{mdv},0\n")
