- An error magnitude that reads `sqrt(IPRED)` no longer breaks a FOCEI fit whose data hold a
  sample with a prediction of exactly 0, such as a pre-dose one. The objective was the failure
  value and the fit never left its initial estimates. The slope of `sqrt` at 0 now reads 0 there
  too, as everywhere else in ferx.
