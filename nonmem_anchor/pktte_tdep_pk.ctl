$PROBLEM Joint PK-TTE, TIME-DEPENDENT DISPOSITION -- anchor for #1920
; The ODE-accumulated hazard integrates a disposition that reads TIME: CL = TVCL*(1 + KT*TIME).
; NONMEM runs $PK at every record and advances TO it under that record's values, so the
; interval ending at a record (an EVID=2 row, an observation, the TTE row itself) runs on
; that record's CL. Until #1920 ferx's hazard pass held CL at TIME = 0 (refused by #1853).
;
; Subjects: 1 = the closed-form fixture of tests/survival_time_dependent_pk.rs (records 1, 8,
; event 20); 2 = a second dose at 12 on residual drug, censored at 24; 3 = an EVID=2 row at 3
; and an event at 5.5; 4 = no Gaussian observation, the event row the only record after
; the dose.
;
; Compared: A(2) (CHZ) and HAZ at every record against ferx predict_survival at eta = 0, and
; per-subject OBJ (.phi) against 2 x ferx individual_nll (constant measured zero on
; pktte_tdep.ctl). MAXEVAL=0 POSTHOC, every THETA FIX, OMEGA 0 FIX (eta = 0).

$INPUT ID TIME DV EVID AMT CMT RATE MDV
$DATA pktte_tdep_pk.csv IGNORE=@

$SUBROUTINES ADVAN13 TOL=10
$MODEL
  COMP=(CENTRAL,DEFDOSE)
  COMP=(CHZ)

$PK
  CL   = THETA(1)*(1.0 + THETA(3)*TIME)*EXP(ETA(1))
  V    = THETA(2)
  H0   = THETA(4)
  BETA = THETA(5)
  K10  = CL/V

$DES
  DADT(1) = -K10*A(1)
  DADT(2) =  H0*EXP(BETA*A(1)/V)

$ERROR
  CONC = A(1)/V
  HAZ  = H0*EXP(BETA*CONC)
  CHZ  = A(2)
  SUR  = EXP(-CHZ)
  IPRED = CONC
  F_FLAG = 0
  IF (CMT.EQ.2) F_FLAG = 1
  Y = IPRED*(1.0 + EPS(1))
  IF (CMT.EQ.2.AND.DV.EQ.1) Y = SUR*HAZ
  IF (CMT.EQ.2.AND.DV.EQ.0) Y = SUR

$THETA
  1.00 FIX   ; 1 TVCL
  10.0 FIX   ; 2 V
  0.05 FIX   ; 3 KT  -- CL spans 1.0 .. 2.2 over the records
  0.02 FIX   ; 4 H0
  0.10 FIX   ; 5 BETA

$OMEGA
  0 FIX

$SIGMA
  0.01

$ESTIMATION METHOD=1 LAPLACE INTER NUMERICAL SLOW MAXEVAL=0 POSTHOC PRINT=1 NOABORT
$TABLE ID TIME CMT DV EVID IPRED CHZ HAZ MDV NOPRINT ONEHEADER NOAPPEND
       FORMAT=s1PE23.16 FILE=pktte_tdep_pk.tab
