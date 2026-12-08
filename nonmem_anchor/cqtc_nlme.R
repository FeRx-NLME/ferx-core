# Third-engine reference for the concentration-QTc anchors (#3163): nlme on the
# datasets written by cqtc_prep.R. Prints OFV (-2 log-likelihood, ML), the fixed
# effects, the variance components and the delta-method 90% CI at GM Cmax, for
# both ML (what FOCE computes exactly for a linear model) and REML (nlme's default).
#
# Usage:  Rscript nonmem_anchor/cqtc_nlme.R [dir with the CSVs]
suppressPackageStartupMessages(library(nlme))
dir <- commandArgs(trailingOnly = TRUE)[1]
if (is.na(dir)) dir <- "nonmem_anchor"

ci90 <- function(b, V, i_int, i_slope, cmax) {
  est <- b[i_int] + b[i_slope] * cmax
  se <- sqrt(V[i_int, i_int] + cmax^2 * V[i_slope, i_slope] + 2 * cmax * V[i_int, i_slope])
  se_nocov <- sqrt(V[i_int, i_int] + cmax^2 * V[i_slope, i_slope])
  z <- qnorm(0.95)
  sprintf("%.4f (%.4f, %.4f)  SE %.5f; SE without the covariance term %.5f",
          est, est - z * se, est + z * se, se, se_nocov)
}

report <- function(label, fit, i_int, i_slope, cmax) {
  b <- fixef(fit)
  V <- vcov(fit)
  vc <- getVarCov(fit)
  cat(sprintf("\n== %s [%s] ==\n-2LL %.4f\n", label, fit$method, -2 * as.numeric(logLik(fit))))
  print(signif(b, 8))
  cat("SE:", signif(sqrt(diag(V)), 6), "\n")
  cat("Omega:\n"); print(signif(unclass(vc), 7))
  cat(sprintf("sigma^2 %.6f\n", fit$sigma^2))
  cat(sprintf("ddQTcF at %.6f: %s\n", cmax, ci90(b, V, i_int, i_slope, cmax)))
}

tcols <- paste0("T", 2:15)
eq1_formula <- as.formula(paste("DV ~ TRT + CONC + BLC +", paste(tcols, collapse = " + ")))
ctrl <- lmeControl(maxIter = 200, msMaxIter = 200, tolerance = 1e-10, msTol = 1e-12)

for (case in list(list("dofetilide", 2.709871), list("verapamil", 1.13591))) {
  d <- read.csv(file.path(dir, sprintf("cqtc_eq1_%s.csv", case[[1]])))
  for (m in c("ML", "REML")) {
    fit <- lme(eq1_formula, random = ~ CONC | ID, data = d, method = m, control = ctrl)
    report(paste("Eq. 1", case[[1]]), fit, "TRT", "CONC", case[[2]])
  }
}

d <- read.csv(file.path(dir, "cqtc_dd_dofetilide.csv"))
for (m in c("ML", "REML")) {
  fit <- lme(DV ~ CONC + BLC, random = list(ID = pdDiag(~ CONC)), data = d, method = m,
             control = ctrl)
  report("ddQTcF dofetilide", fit, "(Intercept)", "CONC", 2.709871)
}
