$PROBLEM ferx #3593 reset_record_tie -- a TTE record between a co-timed reset and a dose
; One compartment, IV bolus into CENTRAL; an exact event on CMT 2 with a
; concentration-driven hazard. At TIME 6, on drug left from the dose at 0, an
; EVID=3/4 reset is listed first and the event after it, so the event reads the
; reset state: 0 drug after EVID=3, the reset dose after EVID=4. Within each pair
; the history before the reset is the same and the event follows the reset, so
; the cumulative hazards are equal and only h(6) can differ.
; ID 1: EVID=3, event, dose 100 (the case). ID 2: EVID=3, event (the control).
; ID 3: EVID=4 AMT 50, event, dose 100: h(6) reads 50/V, so ID 3 - ID 1 = -2*BETA*5.
; ID 4: ID 1's tie in a second period that restarts TIME. ID 5: its control.
$INPUT ID TIME DV EVID AMT CMT MDV
$DATA reset_record_tie.csv IGNORE=@
$SUBROUTINES ADVAN13 TOL=9
$MODEL
  COMP=(CENTRAL,DEFDOSE)
  COMP=(CHZ)
$PK
  CL   = THETA(1)*EXP(ETA(1))
  V    = THETA(2)
  H0   = THETA(3)
  BETA = THETA(4)
$DES
  DADT(1) = -CL/V*A(1)
  DADT(2) =  H0*EXP(BETA*A(1)/V)
$ERROR
  CONC = A(1)/V
  HAZ  = H0*EXP(BETA*CONC)
  CHZ  = A(2)
  SUR  = EXP(-CHZ)
  IPRED = CONC
  F_FLAG = 0
  IF (CMT.EQ.2) F_FLAG = 1
  Y = IPRED + EPS(1)
  IF (CMT.EQ.2.AND.DV.EQ.1) Y = SUR*HAZ
$THETA
  1.0 FIX
  10.0 FIX
  0.05 FIX
  0.1 FIX
$OMEGA 0.04 FIX
$SIGMA 0.04 FIX
$ESTIMATION METHOD=1 LAPLACE INTER MAXEVAL=0 POSTHOC
$TABLE ID TIME EVID CMT DV IPRED HAZ CHZ ETA1 NOPRINT ONEHEADER NOAPPEND FORMAT=s1PE23.16 FILE=reset_record_tie.tab
