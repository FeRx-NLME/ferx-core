#!/usr/bin/env python3
"""Dataset of `reset_tte_family.ctl` (#3803): built-in hazard families across a reset that
restarts TIME. One subject per case; `python3 nonmem_anchor/make_reset_tte_family_fixtures.py`
rewrites `nonmem_anchor/reset_tte_family.csv`.

FAM: 1 exponential, 2 Weibull, 3 Gompertz.
KIND: 1 single event, 2 interval-censored (the DV=0, DV=2 pair), 3 repeated events with
clock = forward, 4 repeated events with clock = reset.
CASE: 0 no reset; 10 and 100: a dose-free first period up to that TIME, then EVID=3 at TIME 0;
1 a first period with its own records, then EVID=3 at TIME 0 and records with TENTRY 5.
NMMDV is NONMEM's MDV: 1 on the DV=0 row of a pair, whose TIME `$ERROR` keeps as the left end.
"""
from pathlib import Path

HEADER = "ID,TIME,DV,EVID,CMT,TENTRY,NMMDV,FAM,KIND,CASE"


def records(kind, entry):
    """The scored rows (TIME, DV, TENTRY, NMMDV) of one period."""
    if kind == 1:
        return [(20, 1, entry, 0)]
    if kind == 2:
        return [(15, 0, entry, 1), (20, 2, entry, 0)]
    last = [(20, 0, entry, 0)]
    return [(5.5, 1, entry, 0), (12, 1, entry, 0)] + last


def first_period(kind):
    return [(4, 1, 0, 0)] if kind == 4 else [(10, 0, 0, 0)]


rows, subject = [HEADER], 0
for fam in (1, 2, 3):
    for kind in (1, 2, 3, 4):
        for case in (0, 10, 100, 1):
            subject += 1
            tail = f"{fam},{kind},{case}"

            def scored(recs):
                rows.extend(f"{subject},{t},{dv},0,2,{e},{m},{tail}" for t, dv, e, m in recs)

            if case == 1:
                scored(first_period(kind))
            elif case:
                rows.append(f"{subject},0,.,2,1,0,1,{tail}")
                rows.append(f"{subject},{case},.,2,1,0,1,{tail}")
            if case:
                rows.append(f"{subject},0,.,3,1,0,1,{tail}")
            scored(records(kind, 5 if case == 1 else 0))
Path(__file__).with_name("reset_tte_family.csv").write_text("\n".join(rows) + "\n")
