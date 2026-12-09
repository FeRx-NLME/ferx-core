$PROBLEM ferx #2568 interleaved_tie -- an observation between two co-timed doses
; One compartment, bolus doses. Each case is paired with a control that lists the
; observation after both doses, so the pair straddles the second dose.
; ID 1: dose 100, obs, dose 50 at the first instant (TIME 0). ID 2: its control.
; ID 3: the same tie at TIME 12, on residual drug. ID 4: its control.
; ID 5: an ADDL-implied dose at 12, obs, an SS=1 dose at 12. ID 6: obs after the SS row.
; ID 7: an ADDL-implied dose at 12, obs, a plain dose at 12.
; ID 8: dose, obs, dose, obs at 12: the second obs sees both doses.
$INPUT ID TIME DV EVID AMT CMT MDV ADDL II SS
$DATA interleaved_tie.csv IGNORE=@
$SUBROUTINE ADVAN1 TRANS2
$PK
  CL = THETA(1)*EXP(ETA(1))
  V  = THETA(2)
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
$TABLE ID TIME EVID PRED IPRED ETA1 NOPRINT ONEHEADER NOAPPEND FORMAT=s1PE23.16 FILE=interleaved_tie.tab
