$PROBLEM #3801 cumulative hazard carried through an EVID=3/4 reset
; The hazard is a compartment, which a reset empties with the others. The EVID=2 row just before
; each reset saves it in HOLD, and HOLD is added back afterwards: the subject stays at risk.
; KIND 1 one event, KIND 2 interval-censored (the DV=0, DV=2 pair), KIND 3 repeated events.
$INPUT ID TIME DV AMT EVID CMT MDV KIND
$DATA hazard_through_reset.csv IGNORE=@
$SUBROUTINE ADVAN13 TOL=10
$MODEL COMP=(CENTRAL,DEFDOSE) COMP=(CHZ)
$PK
  CL   = THETA(1)*EXP(ETA(1))
  V    = THETA(2)
  H0   = THETA(3)
  BETA = THETA(4)
$DES
  DADT(1) = -CL/V*A(1)
  DADT(2) = H0*EXP(BETA*A(1)/V)
$ERROR
  IF (NEWIND.LE.1) HOLD = 0
  IF (NEWIND.LE.1) PREV = 0
  IF (EVID.EQ.2) HOLD = HOLD + A(2)
  HAZ = H0*EXP(BETA*A(1)/V)
  CUM = A(2) + HOLD
  Y = EXP(-(CUM-PREV))
  IF (DV.EQ.1) Y = EXP(-(CUM-PREV))*HAZ
  IF (DV.EQ.2) Y = 1 - EXP(-(CUM-PREV))
  IF (EVID.EQ.0) PREV = CUM
$THETA 1 FIX 10 FIX 0.03 FIX 0.25 FIX
$OMEGA 0 FIX
$ESTIMATION METHOD=0 LIKELIHOOD MAXEVAL=0 FORMAT=s1PE23.16
