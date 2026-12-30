$PROBLEM #3803 built-in hazard families across an EVID=3 that restarts TIME
; Closed-form H and h of TIME, one subject per case (see make_reset_tte_family_fixtures.py).
; FROM is the time the record's cumulative hazard starts at: TENTRY, or the previous event of a
; repeated-event stream. An EVID=3 row starts a new risk window.
$INPUT ID TIME DV EVID CMT TENT MDV FAM KIND CASE
$DATA reset_tte_family.csv IGNORE=@
$SUBROUTINE ADVAN13 TOL=9
$MODEL COMP=(CENTRAL,DEFDOSE) COMP=(EVENT)
$PK
  LAM = THETA(1)*EXP(ETA(1))
  SCL = THETA(2)
  SHP = THETA(3)
  ALP = THETA(4)
  GAM = THETA(5)
$DES
  DADT(1) = 0
  DADT(2) = 0
$ERROR
  IF (NEWIND.LE.1.OR.EVID.EQ.3) THEN
    PREV = 0
    LEFT = 0
    NEV  = 0
  ENDIF
  FROM = PREV
  IF (NEV.EQ.0) FROM = TENT
  UPTO = TIME
; Gap time after the first event of a clock = reset stream
  IF (KIND.EQ.4.AND.NEV.GT.0) UPTO = TIME - PREV
  IF (KIND.EQ.4.AND.NEV.GT.0) FROM = 0
  HTO = LAM*UPTO
  HFR = LAM*FROM
  HLE = LAM*LEFT
  HAZ = LAM
  IF (FAM.EQ.2) HTO = (UPTO/SCL)**SHP
  IF (FAM.EQ.2) HFR = (FROM/SCL)**SHP
  IF (FAM.EQ.2) HLE = (LEFT/SCL)**SHP
  IF (FAM.EQ.2.AND.UPTO.GT.0) HAZ = SHP/SCL*(UPTO/SCL)**(SHP-1)
  IF (FAM.EQ.3) HTO = ALP/GAM*(EXP(GAM*UPTO)-1)
  IF (FAM.EQ.3) HFR = ALP/GAM*(EXP(GAM*FROM)-1)
  IF (FAM.EQ.3) HLE = ALP/GAM*(EXP(GAM*LEFT)-1)
  IF (FAM.EQ.3) HAZ = ALP*EXP(GAM*UPTO)
  Y = EXP(-(HTO-HFR))
  IF (DV.EQ.1) Y = EXP(-(HTO-HFR))*HAZ
  IF (DV.EQ.2) Y = EXP(-(HLE-HFR)) - EXP(-(HTO-HFR))
  IF (EVID.EQ.0.AND.MDV.EQ.1) LEFT = TIME
  IF (KIND.GE.3.AND.DV.EQ.1) PREV = TIME
  IF (KIND.GE.3.AND.DV.EQ.1) NEV = NEV + 1
$THETA 0.05 FIX 20 FIX 1.5 FIX 0.02 FIX 0.05 FIX
$OMEGA 0 FIX
$ESTIMATION METHOD=0 LIKELIHOOD MAXEVAL=0 FORMAT=s1PE23.16
