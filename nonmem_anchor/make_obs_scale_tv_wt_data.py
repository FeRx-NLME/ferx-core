#!/usr/bin/env python3
"""Design for the #3248 anchor: `[scaling] obs_scale = V1` with a time-varying WT on V1.

Pure stdlib and deterministic (no random draws): the anchor compares typical-value
predictions, so DV is a placeholder. Writes two copies of the same records:

  obs_scale_tv_wt.csv       NONMEM keying: dose CMT 1 (first transit compartment),
                            observations CMT 5 (central of the explicit chain)
  obs_scale_tv_wt_ferx.csv  ferx keying for the closed-form `pk two_cpt_transit` model:
                            dose CMT 1, observations CMT 1

Eight subjects, baseline WT in {45, 62, 85, 110} x FORM in {0, 1}. WT is written on every
record and grows linearly, WT(t) = WT0 * (1 + t/96), so it doubles over the profile: V1 on
the last observation is twice the baseline V1. FORM = 1 (MTT x 20) puts the subject in the
flip-flop regime, where ferx serves the closed-form model on its transit ODE twin; FORM = 0
stays on the closed-form walk. Three doses 12 h apart, observations to 96 h, so every
observation after the first dose carries residual drug given at another WT.

Run from nonmem_anchor/:  python3 make_obs_scale_tv_wt_data.py
"""

SUBJECTS = [  # (ID, WT0, FORM)
    (1, 45.0, 0),
    (2, 62.0, 0),
    (3, 85.0, 0),
    (4, 110.0, 0),
    (5, 45.0, 1),
    (6, 62.0, 1),
    (7, 85.0, 1),
    (8, 110.0, 1),
]
DOSES = [0.0, 12.0, 24.0]
OBS = [1.0, 2.0, 4.0, 6.0, 8.0, 11.5, 13.0, 16.0, 23.5, 25.0, 28.0, 36.0, 48.0, 72.0, 96.0]
HEADER = "ID,TIME,DV,AMT,EVID,CMT,MDV,WT,FORM"


def wt(wt0, t):
    return wt0 * (1.0 + t / 96.0)


def rows(obs_cmt):
    out = [HEADER]
    for sid, wt0, form in SUBJECTS:
        events = [(t, "dose") for t in DOSES] + [(t, "obs") for t in OBS]
        for t, kind in sorted(events):
            w = f"{wt(wt0, t):.10g}"
            if kind == "dose":
                out.append(f"{sid},{t:g},0,100,1,1,1,{w},{form}")
            else:
                out.append(f"{sid},{t:g},1,0,0,{obs_cmt},0,{w},{form}")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    with open("obs_scale_tv_wt.csv", "w") as f:
        f.write(rows(5))
    with open("obs_scale_tv_wt_ferx.csv", "w") as f:
        f.write(rows(1))
