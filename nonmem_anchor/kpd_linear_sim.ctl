$PROBLEM #2970 linear K-PD anchor: simulate the response data
; Linear K-PD (Jacqmin et al. 2007): a virtual compartment with unit volume and
; first-order elimination KDE, whose elimination rate KDE*A drives a direct Emax
; response. ADVAN1 with CL = KDE and V fixed to 1, so A(1) is the virtual amount.
; Truth: KDE 0.1 /h, E0 50, EMAX 40, EDK50 2 mg/h; OMEGA 0.1 / 0.04 / 0.1;
; additive SD 2. Design: make_kpd_templates.py.
$INPUT ID TIME AMT CMT EVID MDV DV
$DATA kpd_linear_template.csv IGNORE=@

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

$THETA 0.1 50 40 2
$OMEGA 0.1 0.04 0.1
$SIGMA 4

$SIMULATION (2970) ONLYSIMULATION
$TABLE ID TIME AMT CMT EVID MDV DV NOPRINT NOHEADER NOAPPEND
       FORMAT=s1PE17.9 FILE=kpd_linear_sim.tab
