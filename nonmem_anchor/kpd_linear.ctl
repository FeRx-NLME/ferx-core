$PROBLEM #2970 linear K-PD anchor: FOCEI fit of the NONMEM-simulated responses
; Same model as kpd_linear_sim.ctl (truth KDE 0.1, E0 50, EMAX 40, EDK50 2;
; OMEGA 0.1 / 0.04 / 0.1; additive SD 2), fitted from initial estimates
; deliberately off the truth. ADVAN1 with V fixed to 1 is the closed-form K-PD.
; The ferx twin is examples/kpd_linear_emax.ferx.
$INPUT ID TIME AMT CMT EVID MDV DV
$DATA kpd_linear.csv IGNORE=@

$SUBROUTINE ADVAN1 TRANS2

$PK
KDE   = THETA(1)*EXP(ETA(1))
E0    = THETA(2)*EXP(ETA(2))
EMAX  = THETA(3)
EDK50 = THETA(4)*EXP(ETA(3))
CL = KDE
V  = 1

$ERROR
DR    = KDE*A(1)
IPRED = E0 + EMAX*DR/(EDK50 + DR)
Y     = IPRED + EPS(1)

$THETA (0.001, 0.05, 10)   ; TVKDE   (truth 0.1)
$THETA (1, 40, 500)        ; TVE0    (truth 50)
$THETA (0.1, 30, 500)      ; TVEMAX  (truth 40)
$THETA (0.01, 4, 100)      ; TVEDK50 (truth 2)
$OMEGA 0.05 0.05 0.05
$SIGMA 9                   ; additive variance (truth 4)

$ESTIMATION METHOD=1 INTERACTION MAXEVAL=9999 PRINT=5 NOABORT SIGDIGITS=4
$COVARIANCE MATRIX=R UNCONDITIONAL
