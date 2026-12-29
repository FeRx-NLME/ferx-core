$PROBLEM issue 3786: 41 written-out doses, then samples past II, hand-coded time after dose
$INPUT ID TIME DV EVID AMT CMT MDV II SS
$DATA train_tad_past.csv IGNORE=@
$SUBROUTINES ADVAN13 TOL=9
$MODEL COMP=(CENTRAL,DEFDOSE,DEFOBS)
$PK
; $PK runs at the record that ends an interval: TDOS is the last dose BEFORE that record
  IF (NEWIND.NE.2) TNEXT = 0
  TDOS = TNEXT
  IF (EVID.EQ.1) TNEXT = TIME
  CL = THETA(1)
  V  = THETA(2)
  S1 = V
$DES
  TADX = T - TDOS
  DADT(1) = -(CL/V)*A(1)*(1.0 + 0.03*TADX)
$ERROR
  IPRED = F
  Y = IPRED*(1 + EPS(1))
$THETA 1.0 FIX 20.0 FIX
$OMEGA 0 FIX
$SIGMA 0.01 FIX
$ESTIMATION MAXEVAL=0 METHOD=0 POSTHOC NOABORT
$TABLE ID TIME EVID PRED IPRED NOPRINT ONEHEADER FORMAT=,1PE20.13 FILE=train_tad_past.tab
