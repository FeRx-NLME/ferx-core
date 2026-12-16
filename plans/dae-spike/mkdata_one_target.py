import sys
import numpy as np
from scipy.integrate import solve_ivp
rng=np.random.default_rng(3)
KD,kint,kdeg,R0=1.0,0.05,0.2,5.0; ksyn=kdeg*R0
t=[0.5,1,2,4,8,24,48,72,120,168]
def cf(Ct,Rt):
    B=Ct-Rt-KD; S=np.sqrt(B*B+4*KD*Ct); return 2*KD*Ct/(S-B) if B<0 else 0.5*(B+S)
rows=["ID,TIME,DV,EVID,AMT,CMT,MDV"]
for i in range(1,41):
    kel=0.1*np.exp(0.3*rng.standard_normal())
    f=lambda _,y:[-kel*cf(*y)-kint*(y[0]-cf(*y)), ksyn-kdeg*(y[1]-(y[0]-cf(*y)))-kint*(y[0]-cf(*y))]
    s=solve_ivp(f,(0,168),[100,R0],rtol=1e-10,atol=1e-12,t_eval=t,method="DOP853")
    rows.append(f"{i},0,.,1,100,1,1")
    for tt,a,b in zip(t,*s.y):
        rows.append(f"{i},{tt},{cf(a,b)*np.exp(0.1*rng.standard_normal()):.6g},0,.,1,0")
open(sys.argv[1],'w').write("\n".join(rows)+"\n")
