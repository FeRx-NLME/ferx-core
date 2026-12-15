$PROBLEM ferx #3601 reset_band_dose -- a reset with a dose 1e-13 later in its band
; One compartment, IV bolus into CENTRAL; an exact event on CMT 2 with a
; concentration-driven hazard. On drug left from the dose at 0, an EVID=3 reset
; at TIME 6 and a dose of 100 at TIME 6.0000000000001, 1e-13 later, written in
; the data (#3595, G2 in reset_band_tests.rs). A read at 6 sees the reset (h = H0)
; and not the dose; a read after the dose sees it.
; ID 1: reset, event at 6, dose at 6+1e-13 (the case). ID 2: no dose (control):
; within the pair the history is the same, so only h(6) can differ, and it must not.
; ID 3: reset, dose at 6+1e-13, event at 7. ID 4: no dose (control): the dose
; raises h on (6, 7], so ID 3 - ID 4 is far from 0 on NONMEM's own numbers.
$INPUT ID TIME DV EVID AMT CMT MDV
$DATA reset_band_dose.csv IGNORE=@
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
$TABLE ID TIME EVID CMT DV IPRED HAZ CHZ ETA1 NOPRINT ONEHEADER NOAPPEND FORMAT=s1PE23.16 FILE=reset_band_dose.tab
