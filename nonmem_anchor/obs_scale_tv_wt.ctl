$PROBLEM obs_scale = V1 with a time-varying WT on V1 -- NONMEM anchor for ferx [#3248]
; Typical-value profile of a 2-cpt model with an n = 3 transit absorption chain:
;   CL  = TVCL * (WT/70)^0.75
;   V1  = TVV1 * (WT/70)
;   MTT = TVMTT * (FORM==1 ? 20 : 1)
; WT changes on every record (it doubles over the profile). The observation is S5 = V1:
; NONMEM scales compartment 5 by V1 computed on the current record, the quantity ferx's
; `[scaling] obs_scale = V1` divides by. Before #3248 ferx divided every observation by the
; baseline V1. FORM = 1 (KTR = 0.1 < alpha) is flip-flop, where ferx serves its closed-form
; `pk two_cpt_transit` on the transit ODE twin; FORM = 0 stays on the closed-form walk.
;
; EXPLICIT INTEGER-N TRANSIT CHAIN: for integer n the Savic input is exactly the outflow of an
; Erlang chain of n+1 compartments at rate KTR = (n+1)/MTT, so n = 3 is compartments 1..4 feeding
; central (5), with peripheral (6). All parameters FIX, zero OMEGA/SIGMA: IPRED is the typical
; profile. Data: make_obs_scale_tv_wt_data.py (deterministic design, DV a placeholder).

$INPUT ID TIME DV AMT EVID CMT MDV WT FORM
$DATA obs_scale_tv_wt.csv IGNORE=@

$SUBROUTINES ADVAN13 TOL=12
$MODEL
  COMP=(TR1,DEFDOSE)
  COMP=(TR2)
  COMP=(TR3)
  COMP=(TR4)
  COMP=(CENTRAL,DEFOBS)
  COMP=(PERIPH)

$PK
  FMTT = 1.0
  IF (FORM.EQ.1) FMTT = 20.0
  CL  = THETA(1)*(WT/70.0)**0.75*EXP(ETA(1))
  V1  = THETA(2)*(WT/70.0)
  Q   = THETA(3)
  V2  = THETA(4)
  MTT = THETA(5)*FMTT
  NN  = 3.0
  KTR = (NN + 1.0)/MTT
  K10 = CL/V1
  K12 = Q/V1
  K21 = Q/V2
  S5  = V1

$DES
  DADT(1) = -KTR*A(1)
  DADT(2) =  KTR*A(1) - KTR*A(2)
  DADT(3) =  KTR*A(2) - KTR*A(3)
  DADT(4) =  KTR*A(3) - KTR*A(4)
  DADT(5) =  KTR*A(4) - (K10 + K12)*A(5) + K21*A(6)
  DADT(6) =  K12*A(5) - K21*A(6)

$ERROR
  IPRED = F
  Y = IPRED*(1.0 + EPS(1))

$THETA
  4.0  FIX   ; 1 TVCL
  30.0 FIX   ; 2 TVV1
  3.0  FIX   ; 3 TVQ
  60.0 FIX   ; 4 TVV2
  2.0  FIX   ; 5 TVMTT  -> KTR = 2 (FORM 0), 0.1 (FORM 1)

$OMEGA 0 FIX
$SIGMA 0 FIX
$SIMULATION (3248) ONLYSIMULATION SUBPROBLEMS=1
$TABLE ID TIME IPRED MDV FORM WT NOPRINT NOAPPEND ONEHEADER FORMAT=s1PE23.16 FILE=obs_scale_tv_wt.tab
