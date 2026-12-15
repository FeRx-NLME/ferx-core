# Builds the concentration-QTc anchor datasets (#3163) from PhysioNet ECGRDVQ.
#
# Source: Johannesen L et al. ECG effects of ranolazine, dofetilide, verapamil and
# quinidine in healthy subjects (ECGRDVQ), PhysioNet, doi:10.13026/C2HP45, licensed
# under the Open Data Commons Attribution License v1.0
# (https://opendatacommons.org/licenses/by/1-0/). The CSVs written here are
# aggregates derived from that dataset; see nonmem_anchor/README.md.
#
# Usage:  Rscript nonmem_anchor/cqtc_prep.R [SCR-002.Clinical.Data.csv] [outdir]
# With no file argument the CSV is downloaded from
# https://physionet.org/files/ecgrdvq/1.0.0/SCR-002.Clinical.Data.csv
#
# Pipeline (base R only):
#   1. QTcF = QT / (RR/1000)^(1/3) per ECG replicate, then the mean over the
#      replicates at each subject x period x nominal time.
#   2. Period baseline = mean QTcF over the predose (BASELINE == "Y") replicates;
#      dQTcF = QTcF - baseline.
#   3. Garnett 2018 Eq. 1 data (cqtc_eq1_<drug>.csv): the drug period and the
#      placebo period of every subject, post-dose. TRT = 1 on drug, CONC = 0 on
#      placebo, BLC = period baseline - mean of the period baselines in the file,
#      and one 0/1 column T2..T15 per nominal time after the first (0.5 h is the
#      reference level of the categorical TIME effect).
#   4. Crossover ddQTcF data (cqtc_dd_dofetilide.csv): drug dQTcF minus the
#      time-matched placebo dQTcF of the same subject, BLC centred over the
#      dofetilide period baselines.
# Drug-period records without a concentration are dropped (6 dofetilide rows).
# Concentrations: dofetilide in ng/mL (assay pg/mL / 1000); verapamil in units of
# 100 ng/mL (assay ng/mL / 100), which puts its slope and slope variance on the scale
# of dofetilide's, so one set of initial estimates serves both drugs.

args <- commandArgs(trailingOnly = TRUE)
src <- if (length(args) >= 1) args[1] else
  "https://physionet.org/files/ecgrdvq/1.0.0/SCR-002.Clinical.Data.csv"
outdir <- if (length(args) >= 2) args[2] else "nonmem_anchor"

raw <- read.csv(src, stringsAsFactors = FALSE)
raw$QTcF <- raw$QT / (raw$RR / 1000)^(1 / 3)

agg <- aggregate(QTcF ~ RANDID + EXTRT + TPT + BASELINE, data = raw, FUN = mean)
conc <- aggregate(PCSTRESN ~ RANDID + EXTRT + TPT, data = raw, FUN = mean)
agg <- merge(agg, conc, by = c("RANDID", "EXTRT", "TPT"), all.x = TRUE)

bl <- aggregate(QTcF ~ RANDID + EXTRT, data = agg[agg$BASELINE == "Y", ], FUN = mean)
names(bl)[3] <- "BL"
post <- merge(agg[agg$BASELINE == "N", ], bl, by = c("RANDID", "EXTRT"))
post$dQTcF <- post$QTcF - post$BL

times <- sort(unique(post$TPT))
stopifnot(length(times) == 15)
ids <- sort(unique(post$RANDID))
post$ID <- match(post$RANDID, ids)

eq1 <- function(drug, name, scale) {
  d <- post[post$EXTRT %in% c(drug, "Placebo"), ]
  d$TRT <- as.integer(d$EXTRT == drug)
  d$CONC <- ifelse(d$TRT == 1, d$PCSTRESN / scale, 0)
  d <- d[!is.na(d$CONC), ]
  per <- unique(d[, c("ID", "TRT", "BL")])
  d$BLC <- d$BL - mean(per$BL)
  out <- data.frame(ID = d$ID, TIME = d$TPT, DV = round(d$dQTcF, 4), MDV = 0,
                    TRT = d$TRT, CONC = round(d$CONC, 6), BLC = round(d$BLC, 4))
  for (k in 2:length(times)) out[[paste0("T", k)]] <- as.integer(d$TPT == times[k])
  out <- out[order(out$ID, out$TRT, out$TIME), ]
  write.csv(out, file.path(outdir, sprintf("cqtc_eq1_%s.csv", name)),
            row.names = FALSE, quote = FALSE)
}

dd_dofetilide <- function() {
  d <- post[post$EXTRT == "Dofetilide" & !is.na(post$PCSTRESN), ]
  p <- post[post$EXTRT == "Placebo", c("ID", "TPT", "dQTcF")]
  names(p)[3] <- "dQTcF_pbo"
  d <- merge(d, p, by = c("ID", "TPT"))
  per <- unique(d[, c("ID", "BL")])
  d$BLC <- d$BL - mean(per$BL)
  out <- data.frame(ID = d$ID, TIME = d$TPT, DV = round(d$dQTcF - d$dQTcF_pbo, 4),
                    MDV = 0, CONC = round(d$PCSTRESN / 1000, 6), BLC = round(d$BLC, 4))
  out <- out[order(out$ID, out$TIME), ]
  write.csv(out, file.path(outdir, "cqtc_dd_dofetilide.csv"), row.names = FALSE, quote = FALSE)
}

eq1("Dofetilide", "dofetilide", 1000)
eq1("Verapamil HCL", "verapamil", 100)
dd_dofetilide()

# Geometric-mean Cmax over subjects (observed per-subject maximum), in the CSVs' units.
gm_cmax <- function(drug, scale) {
  d <- post[post$EXTRT == drug & !is.na(post$PCSTRESN), ]
  exp(mean(log(tapply(d$PCSTRESN / scale, d$ID, max))))
}
cat(sprintf("GM Cmax dofetilide %.6f ng/mL, verapamil %.6f x 100 ng/mL\n",
            gm_cmax("Dofetilide", 1000), gm_cmax("Verapamil HCL", 100)))
