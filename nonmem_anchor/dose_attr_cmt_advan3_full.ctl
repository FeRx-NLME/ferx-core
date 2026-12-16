$PROBLEM dose_attr_cmt_advan3_full
; #3620: F and lag belong to the compartment a dose enters. `bare` sets F1/ALAG1
; only (ferx's bare f=/lagtime=); `full` sets every dosed compartment's own.
$INPUT ID TIME DV AMT CMT EVID RATE SS II ADDL MDV
$DATA dose_attr_cmt_advan3.csv IGNORE=@
$SUBROUTINES ADVAN3 TRANS4
$PK
  CL = 1
  V1 = 10
  Q  = 0.5
  V2 = 20
  S1 = V1
  F1 = 0.5
  ALAG1 = 0.4
  F2 = 0.7
  ALAG2 = 0.9
$ERROR
  Y = F + EPS(1)
$THETA (1.0 FIX)   ; unused; NONMEM needs >=1 THETA
$OMEGA 0 FIX
$SIGMA 0.01 FIX
$ESTIMATION MAXEVAL=0 PRINT=1 NOABORT
$TABLE ID TIME CMT PRED NOPRINT ONEHEADER FILE=dose_attr_cmt_advan3_full.tab FORMAT=,1PE17.10
