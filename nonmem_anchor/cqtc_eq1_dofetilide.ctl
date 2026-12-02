$PROBLEM Concentration-QTc white-paper model (Garnett 2018 Eq. 1), dofetilide (#3163)
; dQTcF = (TH1+ETA1) + TH2*TRT + (TH3+ETA2)*CONC + TIME(categorical) + TH4*BLC + EPS1
; Drug and placebo periods of the PhysioNet ECGRDVQ crossover; T2..T15 are the
; 0/1 indicators of the nominal post-dose times after 0.5 h (the reference level).
; Data: cqtc_eq1_dofetilide.csv, built by cqtc_prep.R. ferx twin: cqtc_eq1_fit.ferx
; (same equation, same initial estimates and bounds).
$INPUT ID TIME DV MDV TRT CONC BLC T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 T13 T14 T15
$DATA cqtc_eq1_dofetilide.csv IGNORE=@

$PRED
INT = THETA(1) + ETA(1)
SL  = THETA(3) + ETA(2)
TFX = THETA(5)*T2 + THETA(6)*T3 + THETA(7)*T4 + THETA(8)*T5 + THETA(9)*T6
TFX = TFX + THETA(10)*T7 + THETA(11)*T8 + THETA(12)*T9 + THETA(13)*T10
TFX = TFX + THETA(14)*T11 + THETA(15)*T12 + THETA(16)*T13 + THETA(17)*T14
TFX = TFX + THETA(18)*T15
Y = INT + THETA(2)*TRT + SL*CONC + TFX + THETA(4)*BLC + EPS(1)

$THETA (-100, -10, 100)    ; TVINT
$THETA (-100, 1, 100)      ; TRTFX
$THETA (-1000, 20, 1000)   ; SLOPE
$THETA (-5, -0.3, 5)       ; BLFX
$THETA (-100, 5, 100)      ; TM2
$THETA (-100, 5, 100)      ; TM3
$THETA (-100, 5, 100)      ; TM4
$THETA (-100, 5, 100)      ; TM5
$THETA (-100, 5, 100)      ; TM6
$THETA (-100, 5, 100)      ; TM7
$THETA (-100, 5, 100)      ; TM8
$THETA (-100, 5, 100)      ; TM9
$THETA (-100, 5, 100)      ; TM10
$THETA (-100, 5, 100)      ; TM11
$THETA (-100, 5, 100)      ; TM12
$THETA (-100, 5, 100)      ; TM13
$THETA (-100, 5, 100)      ; TM14
$THETA (-100, 5, 100)      ; TM15
$OMEGA BLOCK(2) 40 -1 40  ; ETA_INT, ETA_SLOPE
$SIGMA 60           ; ADD (variance)

$ESTIMATION METHOD=1 SLOW MAXEVAL=9999 PRINT=5 NOABORT SIGDIGITS=4
$COVARIANCE MATRIX=R UNCONDITIONAL
