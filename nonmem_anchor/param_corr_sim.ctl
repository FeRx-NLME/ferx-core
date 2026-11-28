$PROBLEM Parameter-scale correlation of an OMEGA block, by ETA type (#3256)
; Dataset from param_corr_sim_gen.py (one record per subject).
; Pair A: log-normal CL x additive V. Pair B: log-normal x log-normal.
; Both blocks are [[1, 0.4], [0.4, 1]] (eta-level correlation 0.4).
; Pair C: log-normal CL3 x additive V3 on [[0.5, 0.3], [0.3, 1.5]], unequal
; variances, so the two orientations of the LN x Add formula differ
; (0.3041 with the LN variance in the exponent, 0.2274 swapped, eta-level 0.3464).
$DATA param_corr_sim.csv IGNORE=@
$INPUT ID TIME DV
$PRED
  CL  = THETA(1)*EXP(ETA(1))
  V   = THETA(2) + ETA(2)
  CL2 = THETA(1)*EXP(ETA(3))
  V2  = THETA(2)*EXP(ETA(4))
  CL3 = THETA(1)*EXP(ETA(5))
  V3  = THETA(2) + ETA(6)
  Y   = CL + EPS(1)
$THETA 2.0 5.0
$OMEGA BLOCK(2) 1.0 0.4 1.0
$OMEGA BLOCK(2) 1.0 0.4 1.0
$OMEGA BLOCK(2) 0.5 0.3 1.5
$SIGMA 0.01
$SIMULATION (32560) ONLYSIMULATION SUBPROBLEMS=20
$TABLE ID CL V CL2 V2 CL3 V3 NOHEADER NOPRINT NOAPPEND FORMAT=s1PE17.9 FILE=sim.tab
