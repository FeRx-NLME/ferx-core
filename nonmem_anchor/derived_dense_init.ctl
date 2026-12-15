$PROBLEM #3441 dense [derived] grid: IPRED between records with A_0 and an EVID=4 reset
; One evaluation (MAXEVAL=0 POSTHOC) at fixed parameters. A_0(2) = CONC0*V is laid down at the
; first record and again at the EVID=4 dose at t = 36. The EVID=2 rows every 0.5 h carry the
; subject's static CONC0, so they change nothing NONMEM propagates; at a dose time one sorts
; before the dose (left limit) and one after. Data from derived_dense_init_gen.py.
$INPUT ID TIME DV EVID AMT CMT MDV CONC0
$DATA derived_dense_init.csv IGNORE=@
$SUBROUTINES ADVAN2 TRANS2
$PK
  CL = THETA(1) * EXP(ETA(1))
  V  = THETA(2) * EXP(ETA(2))
  KA = THETA(3) * EXP(ETA(3))
  S2 = V
  A_0(2) = CONC0 * V
$ERROR
  IPRED = F
  Y = F * (1 + EPS(1))
$THETA 2 FIX
$THETA 20 FIX
$THETA 1 FIX
$OMEGA 0.09 FIX
$OMEGA 0.04 FIX
$OMEGA 0.09 FIX
$SIGMA 0.01 FIX
$ESTIMATION METHOD=1 INTERACTION MAXEVAL=0 POSTHOC SIGL=12 NSIG=6
$TABLE ID TIME EVID IPRED ETA1 ETA2 ETA3 PRED NOPRINT ONEHEADER NOAPPEND
       FILE=derived_dense_init.tab FORMAT=,1PE20.12
