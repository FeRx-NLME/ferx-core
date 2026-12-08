$PROBLEM #2970 nonlinear K-PD anchor: simulate the turnover response data
; Nonlinear K-PD (Ooi et al. 2020): a virtual compartment with Michaelis-Menten
; elimination (KM* fixed to 1) drives an indirect-response (turnover) model through
; the amount, A/(A50 + A) - the A50 parameterisation. The response starts at its
; baseline R(0) = KIN/KOUT = BASE.
; Truth: VMAX 1 mg/h, A50 10 mg, BASE 100, KOUT 0.1 /h, IMAX 0.8;
; OMEGA 0.1 / 0.1 / 0.04; additive SD 3. Design: make_kpd_templates.py.
$INPUT ID TIME AMT CMT EVID MDV DV
$DATA kpd_nonlinear_idr_template.csv IGNORE=@

$SUBROUTINE ADVAN13 TOL=10
$MODEL COMP=(VIRT DEFDOSE) COMP=(RESP DEFOBS)

$PK
VMAX = THETA(1)*EXP(ETA(1))
A50  = THETA(2)*EXP(ETA(2))
BASE = THETA(3)*EXP(ETA(3))
KOUT = THETA(4)
IMAX = THETA(5)
KM   = 1
KIN  = BASE*KOUT
A_0(2) = BASE

$DES
INH     = IMAX*A(1)/(A50 + A(1))
DADT(1) = -VMAX*A(1)/(KM + A(1))
DADT(2) = KIN*(1 - INH) - KOUT*A(2)

$ERROR
IPRED = A(2)
Y     = IPRED + EPS(1)

$THETA 1 10 100 0.1 0.8
$OMEGA 0.1 0.1 0.04
$SIGMA 9

$SIMULATION (2970) ONLYSIMULATION
$TABLE ID TIME AMT CMT EVID MDV DV NOPRINT NOHEADER NOAPPEND
       FORMAT=s1PE17.9 FILE=kpd_nonlinear_idr_sim.tab
