# ferx #1609 probe: in-order EVID=3/4 reset inside a running infusion / ADDL train,
# ADVAN2, CL = THETA(1)*(1+0.02*TIME). Straddle pairs: window ends before the reset.
rows=[]
def d(i,t,amt,cmt=1,ii=0,addl=0,rate=0,evid=1): rows.append((i,t,0,evid,amt,cmt,1,ii,addl,rate))
def r(i,t,evid=3,amt=0,cmt=1): rows.append((i,t,0,evid,amt,cmt,1,0,0,0))
def o(i,ts): [rows.append((i,t,0,0,0,2,0,0,0,0)) for t in ts]
def add(i,events):
    ev=sorted(events,key=lambda e:(e[0],e[1]))
    for t,k,f in ev: f()
OBS=[2,6,9.5,11,14,17,19,20,24.5,26,30,36.5,42]
def subj(i,ev):
    allev=[(t,1,(lambda t=t:o(i,[t]))) for t in OBS]+ev
    add(i,allev)
# 1: ADDL q12h x4 from 0 into depot, EVID=3 at 18 (inside train), bolus 100 at 24 (post-reset)
subj(1,[(0,0,lambda:d(1,0,100,ii=12,addl=3)),(18,0,lambda:r(1,18)),(24,0,lambda:d(1,24,100))])
# 2: control: train ends before reset (ADDL=1: doses 0,12), same reset + post-reset dose
subj(2,[(0,0,lambda:d(2,0,100,ii=12,addl=1)),(18,0,lambda:r(2,18)),(24,0,lambda:d(2,24,100))])
# 3: no reset (train live)
subj(3,[(0,0,lambda:d(3,0,100,ii=12,addl=3)),(24,0,lambda:d(3,24,100))])
# 4: EVID=4 (50) at 18 inside train, post-reset dose 24
subj(4,[(0,0,lambda:d(4,0,100,ii=12,addl=3)),(18,0,lambda:r(4,18,evid=4,amt=50)),(24,0,lambda:d(4,24,100))])
# 5: ADDL dose exactly at the reset time: train 0,12,24,36; EVID=3 at 24 (row after parent)
subj(5,[(0,0,lambda:d(5,0,100,ii=12,addl=3)),(24,0,lambda:r(5,24)),(30.5,0,lambda:d(5,30.5,100))])
# 12: #1587 ID 12 geometry + residual drug + post-reset dose: bolus 100 at 0, infusion 100
#     rate 25 at 9 (to 13) into depot, EVID=3 at 10, bolus 100 at 16
subj(12,[(0,0,lambda:d(12,0,100)),(9,0,lambda:d(12,9,100,rate=25)),(10,0,lambda:r(12,10)),(16,0,lambda:d(12,16,100))])
# 13: control: infusion ends before reset (rate 200: 9 to 9.5)
subj(13,[(0,0,lambda:d(13,0,100)),(9,0,lambda:d(13,9,100,rate=200)),(10,0,lambda:r(13,10)),(16,0,lambda:d(13,16,100))])
# 14: central infusion (CMT 2) across reset, same as 12 otherwise
subj(14,[(0,0,lambda:d(14,0,100)),(9,0,lambda:d(14,9,100,cmt=2,rate=25)),(10,0,lambda:r(14,10)),(16,0,lambda:d(14,16,100))])
# 15: ADDL infusion train (2 h, q12h) into depot, EVID=3 at 13 inside 2nd window, bolus 20
subj(15,[(0,0,lambda:d(15,0,100,ii=12,addl=2,rate=50)),(13,0,lambda:r(15,13)),(20,0,lambda:d(15,20,100))])
# 16: restarting clock (shift needed): dose 0, EVID=4 100 at written TIME 0 after obs; obs on restarted clock
for t in [0]: d(16,0,100)
o(16,[2,6,12])
r(16,0,evid=4,amt=100)
o(16,[2,6,12])
import sys
HEAD='ID,TIME,DV,EVID,AMT,CMT,MDV,II,ADDL,RATE\n'
if len(sys.argv) == 1:
    # `python3 reset_window_gen.py` writes reset_window.csv.
    with open('reset_window.csv','w') as f:
        f.write(HEAD)
        for x in rows: f.write(','.join(str(v) for v in x)+'\n')
else:
    # `python3 reset_window_gen.py <sim.tab>` writes reset_window_focei.csv: the same rows
    # without ID 16 (#1978), DV from the table of `reset_window_focei_sim.ctl` (6 decimals)
    # on observation rows. The simulation reads its own DV column but replaces it, so it
    # may run on any version of reset_window_focei.csv.
    tab=[l.split() for l in open(sys.argv[1]) if l.strip() and not l.startswith('TABLE')]
    sim=[dict(zip(tab[0],map(float,r))) for r in tab[1:]]
    kept=[x for x in rows if x[0]!=16]
    assert len(kept)==len(sim),(len(kept),len(sim))
    with open('reset_window_focei.csv','w') as f:
        f.write(HEAD)
        for x,s in zip(kept,sim):
            assert x[0]==int(s['ID']) and abs(x[1]-s['TIME'])<1e-9
            c=[str(v) for v in x]
            c[2]=f"{s['DV']:.6f}" if x[3]==0 else '0'
            f.write(','.join(c)+'\n')
