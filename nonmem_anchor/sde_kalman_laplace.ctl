$PROBLEM sde_kalman_laplace  1-cpt IV SDE, scalar Kalman filter in $PRED (#1285)
$INPUT ID TIME DV EVID=DROP AMT CMT=DROP MDV J T1 T2 T3 T4 T5 Y1 Y2 Y3 Y4 Y5
$DATA sde_kalman.csv IGNORE=@
$PRED
  CL = THETA(1) * EXP(ETA(1))
  V  = THETA(2)
  QD = THETA(3)
  RV = THETA(4)
  K  = CL / V
  X  = 100
  P  = 0
  TP = 0
  IF (J.GE.1) THEN
    E1 = EXP(-K * (T1 - TP))
    X  = X * E1
    P  = P * E1 * E1 + QD / (2 * K) * (1 - E1 * E1)
    TP = T1
  ENDIF
  IF (J.GT.1) THEN
    S = P + RV
    X = X + P / S * (Y1 - X)
    P = P * RV / S
  ENDIF
  IF (J.GE.2) THEN
    E1 = EXP(-K * (T2 - TP))
    X  = X * E1
    P  = P * E1 * E1 + QD / (2 * K) * (1 - E1 * E1)
    TP = T2
  ENDIF
  IF (J.GT.2) THEN
    S = P + RV
    X = X + P / S * (Y2 - X)
    P = P * RV / S
  ENDIF
  IF (J.GE.3) THEN
    E1 = EXP(-K * (T3 - TP))
    X  = X * E1
    P  = P * E1 * E1 + QD / (2 * K) * (1 - E1 * E1)
    TP = T3
  ENDIF
  IF (J.GT.3) THEN
    S = P + RV
    X = X + P / S * (Y3 - X)
    P = P * RV / S
  ENDIF
  IF (J.GE.4) THEN
    E1 = EXP(-K * (T4 - TP))
    X  = X * E1
    P  = P * E1 * E1 + QD / (2 * K) * (1 - E1 * E1)
    TP = T4
  ENDIF
  IF (J.GT.4) THEN
    S = P + RV
    X = X + P / S * (Y4 - X)
    P = P * RV / S
  ENDIF
  IF (J.GE.5) THEN
    E1 = EXP(-K * (T5 - TP))
    X  = X * E1
    P  = P * E1 * E1 + QD / (2 * K) * (1 - E1 * E1)
    TP = T5
  ENDIF
  IF (J.GT.5) THEN
    S = P + RV
    X = X + P / S * (Y5 - X)
    P = P * RV / S
  ENDIF
  IPRED = X
  W = SQRT(P + RV)
  Y = IPRED + W * EPS(1)
$THETA (0.1, 5.0, 50)    ; TVCL
$THETA 50.0 FIX             ; TVV
$THETA 0.5 FIX             ; DIFF_CENTRAL (Q)
$THETA 0.25 FIX             ; ADD variance (R)
$OMEGA 0.09
$SIGMA 1 FIX
$ESTIMATION METHOD=1 LAPLACIAN INTERACTION MAXEVAL=0 POSTHOC NOABORT PRINT=1 SIGL=12
$TABLE ID TIME IPRED W ETA1 NOPRINT ONEHEADER FILE=sde_kalman_laplace.tab FORMAT=,1PE17.10
