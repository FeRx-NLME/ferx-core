$PROBLEM #2369: an ADDL-implied dose at a trough listed before an explicit dose (ADVAN1, CL = TVCL*X)
; Every ID: 100 at 0 with ADDL=1 II=12 (ID 6: II=6), so a dose is implied at II.
; 1 an observation at 12, then an explicit dose at 12 / 2 the mirror, the dose listed first /
; 3 observations at 12 before and after the explicit dose / 4 case 1 in a second period
; opened by EVID=4 with TIME restarting at 0 / 5 case 1 with X = 2 from the rows at 12
; 6 case 1 at II=6 (an [odes] gap at TIME <= 8, #3569) / 7 an EVID=2 row, the observation
; and the dose at 12, X = 2 from the EVID=2 row / 8 as 7 with X = 4 from the observation /
; 9 the observation, the EVID=2 row with X = 4, then the dose
$INPUT ID TIME DV MDV EVID AMT RATE CMT ADDL II X
$DATA addl_trough.csv IGNORE=@
$SUBROUTINES ADVAN1 TRANS2
$PK
  CL = THETA(1)*X*EXP(ETA(1))
  V  = THETA(2)
  S1 = V
$ERROR
  IPRED = F
  Y = IPRED*(1 + EPS(1))
$THETA (0.5 FIX) (10 FIX)
$OMEGA 0.01 FIX
$SIGMA 0.01 FIX
$ESTIMATION METHOD=0 MAXEVAL=0 PRINT=1 NOABORT
$TABLE ID TIME EVID MDV X PRED NOPRINT ONEHEADER FORMAT=s1PE23.16 FILE=addl_trough.tab
