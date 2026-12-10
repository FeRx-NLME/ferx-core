$PROBLEM #3443 dense [derived] grid on two observed compartments (parent CMT 2, metabolite CMT 3)
; One evaluation (MAXEVAL=0 POSTHOC) at fixed parameters. For each of CMT 2 and CMT 3 an EVID=2
; row every 0.5 h carries the WT of the next record (NOCB), so it changes nothing NONMEM
; propagates; its IPRED is the model's readout of that compartment between records. Samples
; alternate between the two compartments. Data from derived_dense_cmt_gen.py.
$INPUT ID TIME DV EVID AMT CMT MDV WT
$DATA derived_dense_cmt.csv IGNORE=@
$SUBROUTINES ADVAN13 TOL=12
$MODEL COMP=(DEPOT DEFDOSE) COMP=(PARENT DEFOBS) COMP=(METAB)
$PK
  CL  = THETA(1) * EXP(ETA(1)) * (WT / 70)
  V   = THETA(2) * EXP(ETA(2))
  KA  = THETA(3)
  CLM = THETA(4) * EXP(ETA(3))
  VM  = THETA(5)
$DES
  DADT(1) = -KA * A(1)
  DADT(2) = KA * A(1) - CL / V * A(2)
  DADT(3) = CL / V * A(2) - CLM / VM * A(3)
$ERROR
  IPRED = A(2) / V
  IF (CMT.EQ.3) IPRED = A(3) / VM
  Y = IPRED * (1 + EPS(1))
$THETA 2 FIX
$THETA 20 FIX
$THETA 1 FIX
$THETA 1 FIX
$THETA 10 FIX
$OMEGA 0.09 FIX
$OMEGA 0.04 FIX
$OMEGA 0.09 FIX
$SIGMA 0.01 FIX
$ESTIMATION METHOD=1 INTERACTION MAXEVAL=0 POSTHOC SIGL=12 NSIG=6
$TABLE ID TIME EVID CMT IPRED ETA1 ETA2 ETA3 NOPRINT ONEHEADER NOAPPEND
       FILE=derived_dense_cmt.tab FORMAT=,1PE20.12
