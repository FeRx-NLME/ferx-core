$PROBLEM #3304 closed-form A_0 re-seed reading a covariate that steps at an EVID=4 reset
; One subject-specific weight before the EVID=4 reset (with dose) at 48, 1.6x that weight on
; the reset row and after. A_0(1) reads WT through its amount; CL reads WT, so the decay of the
; re-seeded baseline does too. NONMEM runs $PK at the reset row and re-applies A_0 there.
$INPUT ID TIME DV AMT EVID CMT MDV WT
$DATA reset_init_cf_cov.csv IGNORE=@
$SUBROUTINE ADVAN1 TRANS2
$PK
  CL = THETA(1)*(WT/70)**0.75*EXP(ETA(1))
  V  = THETA(2)*EXP(ETA(2))
  A_0(1) = THETA(3)*(WT/70)*V
  S1 = V
$ERROR
  IPRED = F
  Y = IPRED*(1 + EPS(1)) + EPS(2)
$THETA
  (0.01, 2.0, 100)   ; TVCL
  (1.0, 20.0, 500)   ; TVV
  (0.01, 3.0, 100)   ; TVBASE
$OMEGA 0.09
$OMEGA 0.04
$SIGMA 0.01
$SIGMA 0.0001 FIX
$ESTIMATION METHOD=1 INTER MAXEVAL=9999 PRINT=5 NOABORT FORMAT=s1PE23.16
$TABLE ID TIME EVID WT CL V IPRED ETA1 ETA2 NOPRINT ONEHEADER NOAPPEND FORMAT=s1PE23.16 FILE=reset_init_cf_cov.tab
