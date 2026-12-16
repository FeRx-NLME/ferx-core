$PROBLEM Joint PK-RTTE, clock-reset, drug-driven ODE hazard on the gap clock -- anchor for #3507
; A repeated-event hazard that reads the PK and the time since the previous event,
; h = H0 * (T - TL) * EXP(BETA*A(2)/V), integrated as a $DES state A(3). TL is the time of the
; subject's previous event record (0 before the first), carried in $PK: the record that ends an
; interval sees the TL of the gap it closes, then an event record moves TNEXT to its own time.
; Each record scores its gap as A(3)(t_k) - A(3)(t_k-1), the hazard at t_k on the closing gap's
; clock. ferx twin: pkrtte_reset_fit.ferx (`TSLE` for T - TL), compared in
; tests/pkrtte_reset_nonmem_anchor.rs on the per-subject OBJ (.phi).
;
; Data: pkrtte_fwd.csv (#3152), 8 subjects, oral doses of 50, 100 or 200 at 0/12/24, censored
; at 36: events shortly after a dose (0.8, 12.5, 13.5 h) and long after one (10.5, 23, 35 h),
; and gaps that span a dose, so the gap clock and the exposure both move.
;
; MAXEVAL=0 POSTHOC, every THETA FIX, OMEGA 0 FIX: ferx and NONMEM at the same point (eta = 0).

$INPUT ID TIME DV EVID AMT CMT RATE MDV
$DATA pkrtte_fwd.csv IGNORE=@

$SUBROUTINES ADVAN13 TOL=9
$MODEL
  COMP=(DEPOT,DEFDOSE)
  COMP=(CENTRAL)
  COMP=(CHZ)

$PK
  IF (NEWIND.NE.2) TNEXT = 0
  TL = TNEXT
  IF (CMT.EQ.3) TNEXT = TIME
  CL   = THETA(1)*EXP(ETA(1))
  V    = THETA(2)
  KA   = THETA(3)
  H0   = THETA(4)
  BETA = THETA(5)

$DES
  DADT(1) = -KA*A(1)
  DADT(2) =  KA*A(1) - CL/V*A(2)
  DADT(3) =  H0*(T - TL)*EXP(BETA*A(2)/V)

$ERROR
  IF (NEWIND.NE.2) OLDCHZ = 0
  CHZ = A(3) - OLDCHZ
  IF (CMT.EQ.3) OLDCHZ = A(3)
  HAZ = H0*(TIME - TL)*EXP(BETA*A(2)/V)
  Y = EXP(-CHZ)
  IF (DV.EQ.1) Y = EXP(-CHZ)*HAZ

$THETA
  2.00 FIX   ; 1 CL   (L/h)
  10.0 FIX   ; 2 V    (L)
  1.00 FIX   ; 3 KA   (1/h)
  0.01 FIX   ; 4 H0   hazard slope in gap time (1/h^2)
  0.20 FIX   ; 5 BETA concentration effect on log-hazard (L/mg)

$OMEGA
  0 FIX      ; IIV CL, zeroed so ferx and NONMEM are compared at eta = 0

$ESTIMATION METHOD=COND LAPLACE LIKELIHOOD MAXEVAL=0 POSTHOC PRINT=1 NOABORT
$TABLE ID TIME CMT DV TL CHZ HAZ MDV NOPRINT ONEHEADER NOAPPEND
       FORMAT=s1PE15.8 FILE=pkrtte_reset.tab
