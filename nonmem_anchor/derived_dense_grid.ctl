$PROBLEM #3423 dense [derived] grid: IPRED between records under a time-varying covariate
; One evaluation (MAXEVAL=0 POSTHOC) at fixed parameters. The EVID=2 rows every 0.5 h carry the
; WT of the next record (NOCB), so they change nothing NONMEM propagates; their IPRED is the
; model's between records. Data from derived_dense_grid_gen.py.
$INPUT ID TIME DV EVID AMT CMT MDV WT
$DATA derived_dense_grid.csv IGNORE=@
$SUBROUTINES ADVAN2 TRANS2
$PK
  CL = THETA(1) * EXP(ETA(1)) * (WT / 70)
  V  = THETA(2) * EXP(ETA(2))
  KA = THETA(3) * EXP(ETA(3))
  S2 = V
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
$TABLE ID TIME EVID IPRED ETA1 ETA2 ETA3 NOPRINT ONEHEADER NOAPPEND
       FILE=derived_dense_grid.tab FORMAT=,1PE20.12
