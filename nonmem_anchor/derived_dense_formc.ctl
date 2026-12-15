$PROBLEM #3442 dense [derived] grid: a Form C output y between records
; One evaluation (MAXEVAL=0 POSTHOC) at fixed parameters, on the #3423 anchor's data plus a
; pre-dose EVID=2 row at each dose (derived_dense_formc.csv, from derived_dense_grid_gen.py). The
; EVID=2 rows every 0.5 h carry the
; WT of the next record (NOCB), so they change nothing NONMEM propagates; their IPRED is the
; output between records. $ERROR reads the depot amount A(1), the row's TIME and WT: the
; ferx `[scaling] y = central / V + 0.01 * depot + 0.5 * TIME / (TIME + 4) + 0.002 * WT`.
$INPUT ID TIME DV EVID AMT CMT MDV WT
$DATA derived_dense_formc.csv IGNORE=@
$SUBROUTINES ADVAN2 TRANS2
$PK
  CL = THETA(1) * EXP(ETA(1)) * (WT / 70)
  V  = THETA(2) * EXP(ETA(2))
  KA = THETA(3) * EXP(ETA(3))
  S2 = V
$ERROR
  IPRED = A(2) / V + 0.01 * A(1) + 0.5 * TIME / (TIME + 4) + 0.002 * WT
  Y = IPRED * (1 + EPS(1))
$THETA 2 FIX
$THETA 20 FIX
$THETA 1 FIX
$OMEGA 0.09 FIX
$OMEGA 0.04 FIX
$OMEGA 0.09 FIX
$SIGMA 0.01 FIX
$ESTIMATION METHOD=1 INTERACTION MAXEVAL=0 POSTHOC SIGL=12 NSIG=6
$TABLE ID TIME EVID IPRED ETA1 ETA2 ETA3 NOPRINT ONEHEADER NOAPPEND
       FILE=derived_dense_formc.tab FORMAT=,1PE20.12
