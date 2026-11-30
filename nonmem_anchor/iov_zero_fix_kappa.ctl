$PROBLEM iov_zero_fix_kappa  warfarin_iov (1-cpt oral, IOV on CL) + IOV placeholders on V and KA held at $OMEGA BLOCK(1) 0 FIX (#3201)
; The reduced model is iov_zero_fix_kappa_null.ctl. ferx removes a `kappa NAME ~ 0 FIX` placeholder
; and NONMEM holds it at 0, so the two objectives are one number.
$INPUT ID TIME DV EVID AMT CMT=DROP RATE=DROP MDV OCC
$DATA warfarin_iov.csv IGNORE=@
$SUBROUTINES ADVAN2 TRANS2
$PK
  IOVCL = 0
  IOVV  = 0
  IOVKA = 0
  IF (OCC.EQ.1) THEN
    IOVCL = ETA(4)
    IOVV  = ETA(6)
    IOVKA = ETA(8)
  ENDIF
  IF (OCC.EQ.2) THEN
    IOVCL = ETA(5)
    IOVV  = ETA(7)
    IOVKA = ETA(9)
  ENDIF
  CL = THETA(1) * EXP(ETA(1) + IOVCL)
  V  = THETA(2) * EXP(ETA(2) + IOVV)
  KA = THETA(3) * EXP(ETA(3) + IOVKA)
  S2 = V
$ERROR
  IPRED = F
  Y = IPRED * (1 + EPS(1))
$THETA (0.001, 0.2, 10.0)   ; TVCL
$THETA (0.1, 10.0, 500.0)   ; TVV
$THETA (0.01, 1.5, 50.0)    ; TVKA
$OMEGA 0.09   ; ETA_CL
$OMEGA 0.04   ; ETA_V
$OMEGA 0.30   ; ETA_KA
$OMEGA BLOCK(1) 0.01  ; KAPPA_CL, occasion 1
$OMEGA BLOCK(1) SAME  ; KAPPA_CL, occasion 2
$OMEGA BLOCK(1) 0 FIX ; placeholder on V, occasion 1
$OMEGA BLOCK(1) SAME  ; placeholder on V, occasion 2
$OMEGA BLOCK(1) 0 FIX ; placeholder on KA, occasion 1
$OMEGA BLOCK(1) SAME  ; placeholder on KA, occasion 2
$SIGMA 0.04
$ESTIMATION METHOD=1 MAXEVAL=0 POSTHOC NOABORT PRINT=1
$TABLE ID TIME OCC IPRED NOPRINT ONEHEADER FILE=iov_zero_fix_kappa.tab FORMAT=,1PE17.10
