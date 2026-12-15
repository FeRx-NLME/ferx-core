$PROBLEM #2970 nonlinear K-PD anchor: FOCEI fit of the NONMEM-simulated responses
; Same model as kpd_nonlinear_idr_sim.ctl (truth VMAX 1, A50 10, BASE 100, KOUT 0.1,
; IMAX 0.8; OMEGA 0.1 / 0.1 / 0.04; additive SD 3), fitted from initial estimates
; deliberately off the truth, with KM* fixed to 1 as Ooi et al. 2020 had to.
; The ferx twin is examples/kpd_nonlinear_a50.ferx.
$INPUT ID TIME AMT CMT EVID MDV DV
$DATA kpd_nonlinear_idr.csv IGNORE=@

$SUBROUTINE ADVAN13 TOL=10
$MODEL COMP=(VIRT DEFDOSE) COMP=(RESP DEFOBS)

$PK
VMAX = THETA(1)*EXP(ETA(1))
A50  = THETA(2)*EXP(ETA(2))
BASE = THETA(3)*EXP(ETA(3))
KOUT = THETA(4)
IMAX = THETA(5)
KM   = 1
KIN  = BASE*KOUT
A_0(2) = BASE

$DES
INH     = IMAX*A(1)/(A50 + A(1))
DADT(1) = -VMAX*A(1)/(KM + A(1))
DADT(2) = KIN*(1 - INH) - KOUT*A(2)

$ERROR
IPRED = A(2)
Y     = IPRED + EPS(1)

$THETA (0.01, 0.7, 100)   ; TVVMAX (truth 1)
$THETA (0.1, 6, 1000)     ; TVA50  (truth 10)
$THETA (1, 80, 1000)      ; TVBASE   (truth 100)
$THETA (0.001, 0.15, 10)  ; TVKOUT (truth 0.1)
$THETA (0.01, 0.6, 1)     ; TVIMAX (truth 0.8)
$OMEGA 0.05 0.05 0.05
$SIGMA 16                 ; additive variance (truth 9)

$ESTIMATION METHOD=1 INTERACTION MAXEVAL=9999 PRINT=5 NOABORT SIGDIGITS=4
$COVARIANCE MATRIX=R UNCONDITIONAL
