#!/usr/bin/env python3
"""Write the #3620 anchor: F and lag belong to the compartment a dose enters.

One dataset per topology (`dose_attr_cmt_advan{2,4,3}.csv`) and two control streams each:
`*_bare.ctl` sets only `F1`/`ALAG1` (what a bare ferx `f=`/`lagtime=` means), `*_full.ctl`
also sets `F2`/`ALAG2` and, where the compartment exists, `F3`/`ALAG3`. Run from
`nonmem_anchor/`: `python3 dose_attr_cmt_gen.py`, then `nmfe76 <stream>.ctl <stream>.lst` for
each of the six streams and `tools/nonmem-extract.py <stream>.lst --out-dir results`.

Subjects (`CMT` numbers; a row naming a compartment the topology lacks is dropped):
  1  CMT 1 bolus, ADDL                       (control: CMT 1 only)
  2  CMT 0 bolus                             (control: the default dose compartment is 1)
  3  CMT 1 bolus, then a CMT 2 bolus with ADDL
  4  CMT 1 bolus, then a CMT 2 infusion (RATE)
  5  CMT 2 SS bolus (II 12), then a CMT 1 bolus
  6  CMT 1 infusion, then a CMT 3 bolus with ADDL
  7  CMT 2 bolus, CMT 1 bolus, CMT 3 bolus, CMT 2 infusion
"""

TOPOLOGIES = {
    # advan: (n compartments that take doses, observed compartment, $PK disposition lines)
    "advan2": (2, 2, ["CL = 1", "V  = 10", "KA = 1", "S2 = V"], "ADVAN2 TRANS2"),
    "advan4": (3, 2, ["CL = 1", "V2 = 10", "Q  = 0.5", "V3 = 20", "KA = 1", "S2 = V2"], "ADVAN4 TRANS4"),
    "advan3": (2, 1, ["CL = 1", "V1 = 10", "Q  = 0.5", "V2 = 20", "S1 = V1"], "ADVAN3 TRANS4"),
}
OBS_T = [0.5, 1, 2, 3, 5, 6.5, 7, 9, 10, 13, 16, 20, 24, 30]
# (F, ALAG) per compartment in the `full` stream; the `bare` stream sets compartment 1's only.
ATTRS = {1: (0.5, 0.4), 2: (0.7, 0.9), 3: (0.6, 0.3)}

# (id, time, amt, cmt, rate, ss, ii, addl)
DOSES = [
    (1, 0, 100, 1, 0, 0, 12, 1),
    (2, 0, 100, 0, 0, 0, 0, 0),
    (3, 0, 100, 1, 0, 0, 0, 0), (3, 6, 50, 2, 0, 0, 12, 1),
    (4, 0, 100, 1, 0, 0, 0, 0), (4, 3, 40, 2, 20, 0, 0, 0),
    (5, 0, 50, 2, 0, 1, 12, 0), (5, 8, 100, 1, 0, 0, 0, 0),
    (6, 0, 100, 1, 50, 0, 0, 0), (6, 8, 30, 3, 0, 0, 12, 1),
    (7, 0, 50, 2, 0, 0, 0, 0), (7, 4, 100, 1, 0, 0, 0, 0), (7, 9, 30, 3, 0, 0, 0, 0),
    (7, 14, 40, 2, 10, 0, 0, 0),
]


def dataset(n_cmt, obs_cmt):
    rows = []
    for sid in range(1, 8):
        for (i, t, amt, cmt, rate, ss, ii, addl) in DOSES:
            if i == sid and cmt <= n_cmt:
                rows.append((sid, t, 0, f"{amt}", cmt, 1, rate, ss, ii, addl, 1))
        for t in OBS_T:
            rows.append((sid, t, 1, ".", obs_cmt, 0, 0, 0, 0, 0, 0))
    # dose before observation at a shared time, as ferx orders them
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    out = ["ID,TIME,DV,AMT,CMT,EVID,RATE,SS,II,ADDL,MDV"]
    for (sid, t, kind, amt, cmt, evid, rate, ss, ii, addl, mdv) in rows:
        dv = "." if kind == 0 else "1"
        out.append(f"{sid},{t},{dv},{amt},{cmt},{evid},{rate},{ss},{ii},{addl},{mdv}")
    return "\n".join(out) + "\n"


def control(advan, variant):
    n_cmt, _, disp, sub = TOPOLOGIES[advan]
    cmts = [1] if variant == "bare" else list(range(1, n_cmt + 1))
    attrs = []
    for c in cmts:
        f, lag = ATTRS[c]
        attrs += [f"F{c} = {f}", f"ALAG{c} = {lag}"]
    name = f"dose_attr_cmt_{advan}_{variant}"
    pk = "\n".join("  " + line for line in disp + attrs)
    return f"""$PROBLEM {name}
; #3620: F and lag belong to the compartment a dose enters. `bare` sets F1/ALAG1
; only (ferx's bare f=/lagtime=); `full` sets every dosed compartment's own.
$INPUT ID TIME DV AMT CMT EVID RATE SS II ADDL MDV
$DATA dose_attr_cmt_{advan}.csv IGNORE=@
$SUBROUTINES {sub}
$PK
{pk}
$ERROR
  Y = F + EPS(1)
$THETA (1.0 FIX)   ; unused; NONMEM needs >=1 THETA
$OMEGA 0 FIX
$SIGMA 0.01 FIX
$ESTIMATION MAXEVAL=0 PRINT=1 NOABORT
$TABLE ID TIME CMT PRED NOPRINT ONEHEADER FILE={name}.tab FORMAT=,1PE17.10
"""


if __name__ == "__main__":
    for advan, (n_cmt, obs_cmt, _, _) in TOPOLOGIES.items():
        with open(f"dose_attr_cmt_{advan}.csv", "w") as fh:
            fh.write(dataset(n_cmt, obs_cmt))
        for variant in ("bare", "full"):
            with open(f"dose_attr_cmt_{advan}_{variant}.ctl", "w") as fh:
                fh.write(control(advan, variant))
