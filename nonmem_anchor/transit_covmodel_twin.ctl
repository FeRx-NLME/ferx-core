$PROBLEM two_cpt_transit (N=3) + covariates on CL, V1, MTT -- NONMEM anchor for ferx [#3243]
; Typical-value profile of ferx's `pk two_cpt_transit` with a [covariate_model]:
;   CL  = TVCL * (WT/70)^THETA(6) * (SEX==1 ? 1 + THETA(7) : 1)
;   V1  = TVV1 * (WT/70)^THETA(8)
;   MTT = TVMTT * (FORM==1 ? 1 + THETA(9) : 1)
; FORM = 1 puts the subject in the flip-flop regime (KTR = 0.1 < alpha), where ferx serves it
; on the transit() ODE twin; FORM = 0 stays on the closed-form walk. Before #3243 the twin
; applied every [covariate_model] factor twice.
;
; EXPLICIT INTEGER-N TRANSIT CHAIN: for integer n the Savic input is exactly the outflow of an
; Erlang chain of n+1 compartments at rate KTR = (n+1)/MTT, so n = 3 is compartments 1..4 feeding
; central (5), with peripheral (6). NONMEM's native dose bookkeeping superposes the three doses.
; All parameters FIX, zero OMEGA/SIGMA: IPRED is the typical profile.
; Data: make_transit_covmodel_twin_data.py (deterministic design, DV a placeholder).

$INPUT ID TIME DV AMT EVID CMT MDV WT SEX FORM
$DATA transit_covmodel_twin.csv IGNORE=@

$SUBROUTINES ADVAN13 TOL=12
$MODEL
  COMP=(TR1,DEFDOSE)
  COMP=(TR2)
  COMP=(TR3)
  COMP=(TR4)
  COMP=(CENTRAL,DEFOBS)
  COMP=(PERIPH)

$PK
  FCLSEX = 1.0
  IF (SEX.EQ.1) FCLSEX = 1.0 + THETA(7)
  FMTT = 1.0
  IF (FORM.EQ.1) FMTT = 1.0 + THETA(9)
  CL  = THETA(1)*(WT/70.0)**THETA(6)*FCLSEX*EXP(ETA(1))
  V1  = THETA(2)*(WT/70.0)**THETA(8)
  Q   = THETA(3)
  V2  = THETA(4)
  MTT = THETA(5)*FMTT
  NN  = 3.0
  KTR = (NN + 1.0)/MTT
  K10 = CL/V1
  K12 = Q/V1
  K21 = Q/V2

$DES
  DADT(1) = -KTR*A(1)
  DADT(2) =  KTR*A(1) - KTR*A(2)
  DADT(3) =  KTR*A(2) - KTR*A(3)
  DADT(4) =  KTR*A(3) - KTR*A(4)
  DADT(5) =  KTR*A(4) - (K10 + K12)*A(5) + K21*A(6)
  DADT(6) =  K12*A(5) - K21*A(6)

$ERROR
  IPRED = A(5)/V1
  Y = IPRED*(1.0 + EPS(1))

$THETA
  4.0  FIX   ; 1 TVCL
  30.0 FIX   ; 2 TVV1
  3.0  FIX   ; 3 TVQ
  60.0 FIX   ; 4 TVV2
  2.0  FIX   ; 5 TVMTT  -> KTR = 2 (FORM 0), 0.1 (FORM 1)
  0.75 FIX   ; 6 THETA_CL_WT
  -0.3 FIX   ; 7 THETA_CL_SEX_1
  1.0  FIX   ; 8 THETA_V1_WT
  19.0 FIX   ; 9 THETA_MTT_FORM_1

$OMEGA 0 FIX
$SIGMA 0 FIX
$SIMULATION (3243) ONLYSIMULATION SUBPROBLEMS=1
$TABLE ID TIME IPRED MDV FORM NOPRINT NOAPPEND ONEHEADER FORMAT=s1PE23.16 FILE=transit_covmodel_twin.tab
