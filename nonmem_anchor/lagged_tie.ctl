$PROBLEM ferx #2568 lagged_tie -- a lagged dose of an interleaved tie arriving at a record
; One compartment, bolus doses, ALAG1 = 1. Each case is paired with a control that lists
; the observation after both doses. The record at TIME t + 1 sees both lagged doses.
; ID 1: dose 100, obs, dose 100 at the first instant (TIME 0), obs at 1 and 2. ID 2: control.
; ID 3: the same tie at TIME 12, on residual drug, obs at 13 and 14. ID 4: its control.
$INPUT ID TIME DV EVID AMT CMT MDV ADDL II SS
$DATA lagged_tie.csv IGNORE=@
$SUBROUTINE ADVAN1 TRANS2
$PK
  CL = THETA(1)*EXP(ETA(1))
  V  = THETA(2)
  ALAG1 = 1
  S1 = V
$ERROR
  IPRED = F
  Y = F + EPS(1)
$THETA
  (2.0 FIX)
  (20.0 FIX)
$OMEGA 0.04
$SIGMA 0.01
$ESTIMATION METHOD=1 INTER MAXEVAL=0 POSTHOC
$TABLE ID TIME EVID PRED IPRED ETA1 NOPRINT ONEHEADER NOAPPEND FORMAT=s1PE23.16 FILE=lagged_tie.tab
