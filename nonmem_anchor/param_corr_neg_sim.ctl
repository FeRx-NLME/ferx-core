$PROBLEM Parameter-scale correlation of a negated ETA (#3262)
; Dataset from param_corr_sim_gen.py (the one param_corr_sim.ctl reads).
; A sibling of param_corr_sim.ctl, so that control stream's random stream,
; and its committed numbers, stay as they are.
; Pair D: log-normal CL x negated log-normal V = THETA(2)*EXP(-ETA(2)).
; Pair E: log-normal CL2 x negated additive V2 = THETA(2) - ETA(4).
; Both blocks are [[1, 0.4], [0.4, 1]]. Unsigned, the pairs would be
; +0.2862 (LN x LN) and +0.3051 (LN x Add); negated, -0.1919 and -0.3051.
$DATA param_corr_sim.csv IGNORE=@
$INPUT ID TIME DV
$PRED
  CL  = THETA(1)*EXP(ETA(1))
  V   = THETA(2)*EXP(-ETA(2))
  CL2 = THETA(1)*EXP(ETA(3))
  V2  = THETA(2) - ETA(4)
  Y   = CL + EPS(1)
$THETA 2.0 5.0
$OMEGA BLOCK(2) 1.0 0.4 1.0
$OMEGA BLOCK(2) 1.0 0.4 1.0
$SIGMA 0.01
$SIMULATION (32620) ONLYSIMULATION SUBPROBLEMS=20
$TABLE ID CL V CL2 V2 NOHEADER NOPRINT NOAPPEND FORMAT=s1PE17.9 FILE=simneg.tab
