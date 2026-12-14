$PROBLEM #3612/#3611: TAFD and TAD in $DES after a reset that restarts TIME
; Two periods per subject, period 2 restarting TIME at 0 (make_reset_clock_tad.py). Two
; boluses per period, so TAD != TAFD after the second. IDs 1-10: an EVID=4 row restarts TIME
; and doses; IDs 11-20: an EVID=3 row restarts TIME, the period's first dose comes 3 h later,
; with two observations before it. A constant input KIN keeps A(1) non-zero there.
; The rule under test: a restart starts a new dose history. T restarts at the reset row in
; $DES (measured for #1978, reset_clock_ode.ctl), and the data carry each record's anchors:
; FDT = the period's first dose time, LDT = the latest dose of the period before the record
; (else FDT). $PK values apply over the interval ending at their record, so both are constant
; over every interval and the right-hand side is smooth there:
;   TAFD = T - FDT     TAD = T - LDT     (both negative before the period's first dose)
; STF/STD, not S1/S2: those are PREDPP compartment scales.
; ADVAN6, not ADVAN13: ADVAN13 aborts with LSODA CODE -3 when an ETA is live in this image
; (see reset_clock_ode.ctl).
$INPUT ID TIME DV AMT EVID CMT MDV FDT LDT
$DATA reset_clock_tad.csv IGNORE=@
$SUBROUTINE ADVAN6 TOL=10
$MODEL COMP=(CENTRAL,DEFDOSE)
$PK
  CL  = THETA(1)*EXP(ETA(1))
  V   = THETA(2)*EXP(ETA(2))
  KIN = THETA(3)
  STF = THETA(4)
  STD = THETA(5)
  FD  = FDT
  LD  = LDT
$DES
  TAFDX = T - FD
  TADX  = T - LD
  DADT(1) = KIN - CL/V*(1 + STF*TAFDX + STD*TADX)*A(1)
$ERROR
  IPRED = A(1)/V
  Y = IPRED*(1 + EPS(1)) + EPS(2)
$THETA
  (0.01, 2.0, 100)   ; TVCL
  (1.0, 20.0, 500)   ; TVV
  (0.01, 2.0, 50)    ; KIN
  (-0.1, 0.01, 1)    ; S_TAFD
  (-0.1, 0.03, 1)    ; S_TAD
$OMEGA 0.09
$OMEGA 0.04
$SIGMA 0.01
$SIGMA 0.0001 FIX
$ESTIMATION METHOD=1 INTER MAXEVAL=9999 PRINT=5 NOABORT FORMAT=s1PE23.16
$TABLE ID TIME EVID IPRED ETA1 ETA2 NOPRINT ONEHEADER NOAPPEND FORMAT=s1PE23.16
       FILE=reset_clock_tad.tab
