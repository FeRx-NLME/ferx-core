#!/usr/bin/env python3
"""Design for the #3243 anchor: a 2-cpt transit model with covariates on CL, V1 and MTT.

Pure stdlib and deterministic (no random draws): the anchor compares typical-value
predictions, so DV is a placeholder. Writes two copies of the same records:

  transit_covmodel_twin.csv       NONMEM keying: dose CMT 1 (first transit compartment),
                                  observations CMT 5 (central of the explicit chain)
  transit_covmodel_twin_ferx.csv  ferx keying: dose CMT 1, observations CMT 2 (central of
                                  `two_cpt_transit`, whose CMT 1 is the depot; #3621)

Eight subjects, WT in {45, 62, 85, 110} x FORM in {0, 1}, SEX alternating. FORM = 1 is a
slow formulation (MTT x 20, KTR = 0.1 h^-1), which puts every FORM = 1 subject in the
flip-flop regime (alpha > KTR) so ferx serves it on the transit ODE twin; FORM = 0
(KTR = 2 h^-1) stays on the closed-form walk. Three doses 12 h apart, observations to
96 h, so every observation after the first dose carries residual drug.

Run from nonmem_anchor/:  python3 make_transit_covmodel_twin_data.py
"""

SUBJECTS = [  # (ID, WT, SEX, FORM)
    (1, 45.0, 0, 0),
    (2, 62.0, 1, 0),
    (3, 85.0, 0, 0),
    (4, 110.0, 1, 0),
    (5, 45.0, 1, 1),
    (6, 62.0, 0, 1),
    (7, 85.0, 1, 1),
    (8, 110.0, 0, 1),
]
DOSES = [0.0, 12.0, 24.0]
OBS = [1.0, 2.0, 4.0, 6.0, 8.0, 11.5, 13.0, 16.0, 23.5, 25.0, 28.0, 36.0, 48.0, 72.0, 96.0]
HEADER = "ID,TIME,DV,AMT,EVID,CMT,MDV,WT,SEX,FORM"


def rows(obs_cmt):
    out = [HEADER]
    for sid, wt, sex, form in SUBJECTS:
        events = [(t, "dose") for t in DOSES] + [(t, "obs") for t in OBS]
        for t, kind in sorted(events):
            if kind == "dose":
                out.append(f"{sid},{t:g},0,100,1,1,1,{wt:g},{sex},{form}")
            else:
                out.append(f"{sid},{t:g},1,0,0,{obs_cmt},0,{wt:g},{sex},{form}")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    with open("transit_covmodel_twin.csv", "w") as f:
        f.write(rows(5))
    with open("transit_covmodel_twin_ferx.csv", "w") as f:
        f.write(rows(2))
