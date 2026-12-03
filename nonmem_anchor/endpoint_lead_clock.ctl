$PROBLEM ferx #3095 endpoint_lead_clock -- a leading endpoint row starts the integration clock
; endpoint_lead_clock.csv with each count row (CMT 3) written as the record NONMEM sees it:
; EVID=2, MDV=1. A_0 is laid down at the subject's first record, so R starts at it.
$INPUT ID TIME DV MDV EVID AMT CMT
$DATA endpoint_lead_clock_nm.csv IGNORE=@
$SUBROUTINE ADVAN13 TOL=10
$MODEL
  COMP=(CENTRAL, DEFDOSE)
  COMP=(RESP)
$PK
  KIN  = THETA(1)
  KOUT = THETA(2)
  BASE = THETA(3)
  KE   = THETA(4)
  A_0(2) = BASE
$DES
  DADT(1) = -KE*A(1)
  DADT(2) = KIN - KOUT*(1 + A(1)/10)*A(2)
$ERROR
  IPRED = A(2)
  Y = IPRED + EPS(1)
$THETA
  (1.0 FIX)
  (0.1 FIX)
  (20.0 FIX)
  (0.3 FIX)
$OMEGA 0 FIX
$SIGMA 0.01 FIX
$ESTIMATION MAXEVAL=0 METHOD=1 INTER
$TABLE ID TIME EVID IPRED NOPRINT ONEHEADER NOAPPEND FORMAT=s1PE23.16 FILE=endpoint_lead_clock.tab
