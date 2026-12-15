$PROBLEM Placebo-corrected (ddQTcF) concentration-QTc model, dofetilide (#3163)
; ddQTcF = (TH1 + TH3*BLC + ETA1) + (TH2 + ETA2)*CONC + EPS1
; Crossover: drug dQTcF minus the subject's time-matched placebo dQTcF.
; Data: cqtc_dd_dofetilide.csv, built by cqtc_prep.R. ferx twin: cqtc_dd_fit.ferx.
$INPUT ID TIME DV MDV CONC BLC
$DATA cqtc_dd_dofetilide.csv IGNORE=@

$PRED
INT = THETA(1) + THETA(3)*BLC + ETA(1)
SL  = THETA(2) + ETA(2)
Y = INT + SL*CONC + EPS(1)

$THETA (-50, 0.1, 50)    ; TVINT
$THETA (-50, 20, 100)  ; SLOPE
$THETA (-2, 0.01, 2)      ; BLFX
$OMEGA 100             ; ETA_INT
$OMEGA 10              ; ETA_SLOPE
$SIGMA 100             ; ADD (variance)

$ESTIMATION METHOD=1 SLOW MAXEVAL=9999 PRINT=5 NOABORT SIGDIGITS=4
$COVARIANCE MATRIX=R UNCONDITIONAL
