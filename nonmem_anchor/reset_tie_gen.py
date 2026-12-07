# ferx #3470: an EVID=3/4 reset written at the same TIME as an earlier record (a tie),
# inside a running ADDL train or infusion. Rows are written in FILE ORDER as listed.
# ADVAN2-shaped: depot (1) -> central (2), obs on CMT 2. Every cell is multi-dose with drug
# in the body at the reset and a dose after it.
import sys
rows=[]
def d(i,t,amt=100,cmt=1,ii=0,addl=0,rate=0): rows.append((i,t,0,1,amt,cmt,1,ii,addl,rate))
def r(i,t,evid=3,amt=0,cmt=1,ii=0,addl=0): rows.append((i,t,0,evid,amt,cmt,1,ii,addl,0))
def o(i,*ts): [rows.append((i,t,0,0,0,2,0,0,0,0)) for t in ts]
PRE=(2,6,9.5,11,14,17); POST=(19,20,24.5,26,31,36.5,42)
# 1: the issue's case. ADDL 0/12/24/36, obs 18, EVID=3 18 (tie), bolus 30.
d(1,0,ii=12,addl=3); o(1,*PRE); o(1,18); r(1,18); o(1,*POST[:4]); d(1,30); o(1,*POST[4:])
# 2: as 1, EVID=4 (50) at the tie.
d(2,0,ii=12,addl=3); o(2,*PRE); o(2,18); r(2,18,evid=4,amt=50); o(2,*POST[:4]); d(2,30); o(2,*POST[4:])
# 3: control: reset row BEFORE the obs at 18 (in-order reset, #1609 path); obs 18 reads 0.
d(3,0,ii=12,addl=3); o(3,*PRE); r(3,18); o(3,18); o(3,*POST[:4]); d(3,30); o(3,*POST[4:])
# 4: control: no reset (train live).
d(4,0,ii=12,addl=3); o(4,*PRE); o(4,18); o(4,*POST[:4]); d(4,30); o(4,*POST[4:])
# 5: a dose record tied: bolus depot at 18, then EVID=3 at 18 (wipes it).
d(5,0,ii=12,addl=3); o(5,*PRE); d(5,18); r(5,18); o(5,*POST[:4]); d(5,30); o(5,*POST[4:])
# 6: obs on an implied dose time (24), EVID=3 at 24.
d(6,0,ii=12,addl=3); o(6,*PRE,19,20); o(6,24); r(6,24); o(6,24.5,26); d(6,30); o(6,31,36.5,42)
# 7: depot infusion 14-22 (rate 12.5), obs 18, EVID=3 18.
d(7,0); o(7,*PRE[:5]); d(7,14,rate=12.5); o(7,17,18); r(7,18); o(7,*POST[:4]); d(7,30); o(7,*POST[4:])
# 8: as 7, central infusion.
d(8,0); o(8,*PRE[:5]); d(8,14,cmt=2,rate=12.5); o(8,17,18); r(8,18); o(8,*POST[:4]); d(8,30); o(8,*POST[4:])
# 9: ADDL infusion train (2 h, q12, ADDL=2) into depot, obs 13, EVID=3 13 (inside 2nd window).
d(9,0,ii=12,addl=2,rate=50); o(9,2,6,9.5,11,12.5,13); r(9,13); o(9,14,17,19,20); d(9,22); o(9,24.5,26,31,36.5,42)
# 10: two obs at 18, reset, then an obs at 18 after the reset (reads 0).
d(10,0,ii=12,addl=3); o(10,*PRE); o(10,18,18); r(10,18); o(10,18); o(10,*POST[:4]); d(10,30); o(10,*POST[4:])
# 11: obs 18, EVID=3 18, bolus 18 (after reset, live), obs 18 after it.
d(11,0,ii=12,addl=3); o(11,*PRE); o(11,18); r(11,18); d(11,18); o(11,18); o(11,*POST)
# 12: a restart (#1978), then a tie: dose 0 q4 ADDL=4, obs 2, 6, 12; EVID=4 (100, q4 ADDL=4)
#     at written TIME 0; then obs 2, 6, 9, EVID=3 at 9, bolus 10, obs 11, 14, 20.
d(12,0,ii=4,addl=4); o(12,2,6,12); r(12,0,evid=4,amt=100,ii=4,addl=4); o(12,2,6,9); r(12,9); d(12,10); o(12,11,14,20)
# 13: central ADDL 0/12/24/36 (CMT 2), obs 24 (on the implied dose), EVID=3 24, depot bolus 30.
d(13,0,cmt=2,ii=12,addl=3); o(13,2,6,9.5,11,14,17,19,20); o(13,24); r(13,24); o(13,24.5,26); d(13,30); o(13,31,36.5,42)
# 14: control for 13: no reset (does the obs at 24 see the implied central dose?).
d(14,0,cmt=2,ii=12,addl=3); o(14,2,6,9.5,11,14,17,19,20); o(14,24); o(14,24.5,26); d(14,30); o(14,31,36.5,42)
# 15: explicit central bolus 18, obs 18 (post-dose), EVID=3 18, depot bolus 30.
d(15,0,ii=12,addl=3); o(15,*PRE); d(15,18,cmt=2); o(15,18); r(15,18); o(15,*POST[:4]); d(15,30); o(15,*POST[4:])
# 16: a tie at small TIME (ulp(1) = 2.2e-16, under the 1e-15 break dedup): central bolus 0,
#     obs 0.5, 1, EVID=3 1, obs 1.5, 2, depot bolus 3, obs 4, 6, 9.
d(16,0,cmt=2); o(16,0.5,1); r(16,1); o(16,1.5,2); d(16,3); o(16,4,6,9)
# 17: the tie at small TIME after a co-timed central dose: bolus 0, obs 0.5, central bolus 1,
#     obs 1, EVID=3 1, obs 1.5, 2, depot bolus 3, obs 4, 6, 9.
d(17,0,cmt=2); o(17,0.5); d(17,1,cmt=2); o(17,1); r(17,1); o(17,1.5,2); d(17,3); o(17,4,6,9)
HEAD='ID,TIME,DV,EVID,AMT,CMT,MDV,II,ADDL,RATE\n'
if len(sys.argv) == 1:
    # `python3 reset_tie_gen.py` writes reset_tie.csv.
    with open('reset_tie.csv','w') as f:
        f.write(HEAD)
        for x in rows: f.write(','.join(str(v) for v in x)+'\n')
else:
    # `python3 reset_tie_gen.py <sim.tab>` writes reset_tie_focei.csv: the same rows without
    # ID 12 (#1978), DV from the table of `reset_tie_focei_sim.ctl` (6 decimals) on
    # observation rows. The simulation replaces its DV column, so it may run on any version
    # of reset_tie_focei.csv.
    tab=[l.split() for l in open(sys.argv[1]) if l.strip() and not l.startswith('TABLE')]
    sim=[dict(zip(tab[0],map(float,r))) for r in tab[1:]]
    kept=[x for x in rows if x[0]!=12]
    assert len(kept)==len(sim),(len(kept),len(sim))
    with open('reset_tie_focei.csv','w') as f:
        f.write(HEAD)
        for x,s in zip(kept,sim):
            assert x[0]==int(s['ID']) and abs(x[1]-s['TIME'])<1e-9
            c=[str(v) for v in x]
            c[2]=f"{s['DV']:.6f}" if x[3]==0 else '0'
            f.write(','.join(c)+'\n')
