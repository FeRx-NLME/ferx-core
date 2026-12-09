$PROBLEM ferx #2568 tte_dose_tie -- a time-to-event record co-timed with a dose
; One compartment, IV bolus into CENTRAL; an exact event on CMT 2 with a
; concentration-driven hazard. Only the hazard at the event time sees the
; bolus (the cumulative hazard is continuous across it), so each pair differs
; by -2*BETA*(dose/V) in -2LL.
; ID 1: event, then dose at 6 (pre-dose hazard). ID 2: dose, then event (control).
; ID 3: dose 100, event, dose 50 at 6 (sees the first). ID 4: both doses, then event.
$INPUT ID TIME DV EVID AMT CMT MDV
$DATA tte_dose_tie.csv IGNORE=@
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
$TABLE ID TIME EVID CMT DV IPRED HAZ CHZ ETA1 NOPRINT ONEHEADER NOAPPEND FORMAT=s1PE23.16 FILE=tte_dose_tie.tab
