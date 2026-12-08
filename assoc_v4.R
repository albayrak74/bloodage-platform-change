suppressMessages({library(survival); library(survey); library(mice); library(mitools)})
options(survey.lonely.psu = "adjust")
D <- read.csv("out/forR.csv")
D$race <- factor(D$RIDRETH1); D$smoke <- factor(D$smoke)
D$BAuse <- ifelse(D$set == "DER", D$BA_en_oof, D$BA_en)
D$GBuse <- ifelse(D$set == "DER", D$oof_BA_gb, D$BA_gb)
D$KDuse <- ifelse(D$set == "DER", D$oof_kdm, D$kdm)
res <- list(); add <- function(...) res[[length(res) + 1]] <<- data.frame(...)
gapz <- function(x, age) { r <- resid(lm(x ~ age, na.action = na.exclude)); r / sd(r, na.rm = TRUE) }
sdgap <- function(x, age) sd(resid(lm(x ~ age)), na.rm = TRUE)
COV1 <- "RIDAGEYR + female + race + smoke + BMXBMI + INDFMPIR"
COV2 <- paste(COV1, "+ cvd + cancer + diabetes + ckd + liver + copd + htn_sr + n_rx + diuretic + statin")
fitsvy <- function(d, f, w = d$w) {
  des <- svydesign(id = ~SDMVPSU, strata = ~SDMVSTRA, weights = w, nest = TRUE, data = d)
  m <- svycoxph(as.formula(f), design = des); c(exp(coef(m)[1]), exp(confint(m)[1, ]))
}
SETS <- commandArgs(trailingOnly = TRUE)
for (s in SETS) {
  res <- list()
  d <- subset(D, set == s & RIDAGEYR < 80)
  d$g_en <- gapz(d$BAuse, d$RIDAGEYR); d$g_gb <- gapz(d$GBuse, d$RIDAGEYR); d$g_kdm <- gapz(d$KDuse, d$RIDAGEYR)
  d$g_fi <- as.numeric(scale(resid(lm(FI_lab ~ RIDAGEYR, data = d, na.action = na.exclude))))
  if (mean(!is.na(d$PhenoAge)) > 0.5) d$g_pa <- gapz(d$PhenoAge, d$RIDAGEYR) else d$g_pa <- NA
  add(set = s, analysis = "SD of age gap (years)", exposure = c("BloodAge-EN", "Boosted", "KDM", "PhenoAge"),
      HR = c(sdgap(d$BAuse, d$RIDAGEYR), sdgap(d$GBuse, d$RIDAGEYR), sdgap(d$KDuse, d$RIDAGEYR), if (all(is.na(d$g_pa))) NA else sdgap(d$PhenoAge[!is.na(d$PhenoAge)], d$RIDAGEYR[!is.na(d$PhenoAge)])), lo = NA, hi = NA, n = nrow(d), deaths = sum(d$dead))
  dc <- d[complete.cases(d[, c("smoke", "BMXBMI", "INDFMPIR", "cvd", "cancer", "diabetes", "ckd", "liver", "copd", "htn_sr", "n_rx", "diuretic", "statin")]), ]
  for (ex in c("g_en", "g_gb", "g_kdm", "g_fi", "g_pa")) {
    if (all(is.na(d[[ex]]))) next
    for (cv in c("COV1", "COV2")) {
      dd <- dc[!is.na(dc[[ex]]), ]
      r <- fitsvy(dd, paste0("Surv(fu_y, dead) ~ ", ex, " + ", get(cv)))
      add(set = s, analysis = paste0("all-cause, ", cv, ", complete case, weighted"), exposure = ex, HR = r[1], lo = r[2], hi = r[3], n = nrow(dd), deaths = sum(dd$dead))
    }
  }
  # cause-specific and Fine-Gray (heart, cancer) for BloodAge-EN gap, COV2
  for (cause in c("death_heart", "death_cancer")) {
    r <- fitsvy(dc, paste0("Surv(fu_y, ", cause, ") ~ g_en + ", COV2))
    add(set = s, analysis = paste0(cause, " cause-specific, COV2, weighted"), exposure = "g_en", HR = r[1], lo = r[2], hi = r[3], n = nrow(dc), deaths = sum(dc[[cause]]))
    ev <- with(dc, ifelse(dead == 0, 0, ifelse(get(cause) == 1, 1, 2)))
    dfg <- dc; dfg$ev <- factor(ev, 0:2, c("censor", "cause", "other"))
    fg <- finegray(Surv(fu_y, ev) ~ ., data = dfg[, c("fu_y", "ev", "g_en", "RIDAGEYR", "female", "race", "smoke", "BMXBMI", "INDFMPIR", "cvd", "cancer", "diabetes", "ckd", "liver", "copd", "htn_sr", "n_rx", "diuretic", "statin")], etype = "cause")
    m <- coxph(as.formula(paste0("Surv(fgstart, fgstop, fgstatus) ~ g_en + ", COV2)), data = fg, weights = fgwt)
    add(set = s, analysis = paste0(cause, " Fine-Gray subdistribution, COV2, unweighted"), exposure = "g_en", HR = exp(coef(m)[1]), lo = exp(confint(m)[1, 1]), hi = exp(confint(m)[1, 2]), n = nrow(dc), deaths = sum(dc[[cause]]))
  }
  # sensitivity: inverse probability of inclusion weights; free of major disease; landmark 2 y (DER, V1)
  r <- fitsvy(dc, paste0("Surv(fu_y, dead) ~ g_en + ", COV2), w = dc$w / dc$p_incl)
  add(set = s, analysis = "all-cause, COV2, survey x inverse-probability-of-inclusion weights", exposure = "g_en", HR = r[1], lo = r[2], hi = r[3], n = nrow(dc), deaths = sum(dc$dead))
  dh <- subset(dc, cvd == 0 & cancer == 0 & diabetes == 0 & ckd == 0 & liver == 0 & copd == 0)
  r <- fitsvy(dh, paste0("Surv(fu_y, dead) ~ g_en + ", COV1))
  add(set = s, analysis = "all-cause, free of CVD/cancer/diabetes/CKD/liver disease/COPD, COV1", exposure = "g_en", HR = r[1], lo = r[2], hi = r[3], n = nrow(dh), deaths = sum(dh$dead))
  if (s != "V2") {
    dl <- subset(dc, fu_y > 2); dl$fu2 <- dl$fu_y - 2
    r <- fitsvy(dl, paste0("Surv(fu2, dead) ~ g_en + ", COV2))
    add(set = s, analysis = "all-cause, COV2, 2-year landmark", exposure = "g_en", HR = r[1], lo = r[2], hi = r[3], n = nrow(dl), deaths = sum(dl$dead))
  }
  # multiple imputation of covariates (m = 10), survey-weighted, pooled with Rubin's rules (all participants < 80)
  vars <- c("g_en", "RIDAGEYR", "female", "race", "smoke", "BMXBMI", "INDFMPIR", "cvd", "cancer", "diabetes", "ckd", "liver", "copd", "htn_sr", "n_rx", "diuretic", "statin", "dead", "fu_y", "SDMVPSU", "SDMVSTRA", "w")
  dm <- d[, vars]; dm$na <- nelsonaalen(dm, fu_y, dead)
  for (v in c("cvd", "cancer", "diabetes", "ckd", "liver", "copd", "htn_sr", "diuretic", "statin")) dm[[v]] <- factor(dm[[v]])
  pm <- make.predictorMatrix(dm); pm[, c("SDMVPSU", "SDMVSTRA", "w", "fu_y")] <- 0
  imp <- mice(dm, m = 10, predictorMatrix = pm, printFlag = FALSE, seed = 2026)
  fits <- lapply(1:10, function(i) { di <- complete(imp, i); des <- svydesign(id = ~SDMVPSU, strata = ~SDMVSTRA, weights = ~w, nest = TRUE, data = di)
    svycoxph(as.formula(paste0("Surv(fu_y, dead) ~ g_en + ", COV2)), design = des) })
  mi <- MIcombine(fits); b <- coef(mi)[1]; se <- sqrt(diag(vcov(mi)))[1]
  add(set = s, analysis = "all-cause, COV2, multiple imputation (m=10), weighted [PRIMARY]", exposure = "g_en", HR = exp(b), lo = exp(b - 1.96 * se), hi = exp(b + 1.96 * se), n = nrow(dm), deaths = sum(dm$dead))
  fits1 <- lapply(1:10, function(i) { di <- complete(imp, i); des <- svydesign(id = ~SDMVPSU, strata = ~SDMVSTRA, weights = ~w, nest = TRUE, data = di)
    svycoxph(as.formula(paste0("Surv(fu_y, dead) ~ g_en + ", COV1)), design = des) })
  mi <- MIcombine(fits1); b <- coef(mi)[1]; se <- sqrt(diag(vcov(mi)))[1]
  add(set = s, analysis = "all-cause, COV1, multiple imputation (m=10), weighted", exposure = "g_en", HR = exp(b), lo = exp(b - 1.96 * se), hi = exp(b + 1.96 * se), n = nrow(dm), deaths = sum(dm$dead))
  # proportional hazards: Schoenfeld test and period-specific HRs (unweighted, COV2, complete case)
  m <- coxph(as.formula(paste0("Surv(fu_y, dead) ~ g_en + ", COV2)), data = dc); z <- cox.zph(m, transform = "km")
  add(set = s, analysis = "Schoenfeld test for age gap (chi2, p)", exposure = "g_en", HR = z$table["g_en", "chisq"], lo = z$table["g_en", "p"], hi = z$table["GLOBAL", "p"], n = nrow(dc), deaths = sum(dc$dead))
  cuts <- if (s == "DER") c(0, 5, 10, 25) else if (s == "V1") c(0, 2, 4, 10) else c(0, 1, 2, 10)
  dcs <- dc; dcs$fu_y <- pmax(dcs$fu_y, 1/24)
  sp <- survSplit(Surv(fu_y, dead) ~ ., data = dcs, cut = cuts[2:(length(cuts) - 1)], episode = "per")
  m <- coxph(as.formula(paste0("Surv(tstart, fu_y, dead) ~ g_en:strata(per) + ", COV2)), data = sp)
  cf <- grep("g_en", names(coef(m)))
  add(set = s, analysis = paste0("period-specific HR, cuts ", paste(cuts, collapse = "-")), exposure = names(coef(m))[cf], HR = exp(coef(m)[cf]), lo = exp(confint(m)[cf, 1]), hi = exp(confint(m)[cf, 2]), n = nrow(dc), deaths = sum(dc$dead))
  # functional outcomes and cognition, adults aged 60-79 (cross-sectional), survey-weighted logistic / linear
  d6 <- subset(dc, RIDAGEYR >= 60)
  for (y in c("adl_diff", "mob_diff", "srh_poor")) for (cv in c("COV1", "COV2")) {
    dd <- d6[!is.na(d6[[y]]), ]; des <- svydesign(id = ~SDMVPSU, strata = ~SDMVSTRA, weights = ~w, nest = TRUE, data = dd)
    for (ex in c("g_en", "g_fi")) {
      m <- svyglm(as.formula(paste0(y, " ~ ", ex, " + ", get(cv))), design = des, family = quasibinomial())
      add(set = s, analysis = paste0(y, ", age 60-79, OR per SD, ", cv), exposure = ex, HR = exp(coef(m)[2]), lo = exp(confint(m)[2, 1]), hi = exp(confint(m)[2, 2]), n = nrow(dd), deaths = sum(dd[[y]]))
    }
  }
  if (sum(!is.na(d6$DSST)) > 500) {
    dd <- d6[!is.na(d6$DSST), ]; des <- svydesign(id = ~SDMVPSU, strata = ~SDMVSTRA, weights = ~w, nest = TRUE, data = dd)
    for (cv in c("COV1", "COV2")) { m <- svyglm(as.formula(paste0("DSST ~ g_en + ", get(cv))), design = des)
      add(set = s, analysis = paste0("DSST score, age 60-79, beta per SD, ", cv), exposure = "g_en", HR = coef(m)[2], lo = confint(m)[2, 1], hi = confint(m)[2, 2], n = nrow(dd), deaths = NA) }
  }
  # older adults 65-79: BloodAge-EN gap vs FI-Lab, mutually adjusted
  d5 <- subset(dc, RIDAGEYR >= 65 & !is.na(g_fi))
  for (f in c("g_en", "g_fi", "g_en + g_fi")) {
    des <- svydesign(id = ~SDMVPSU, strata = ~SDMVSTRA, weights = ~w, nest = TRUE, data = d5)
    m <- svycoxph(as.formula(paste0("Surv(fu_y, dead) ~ ", f, " + ", COV2)), design = des); k <- grep("^g_", names(coef(m)))
    add(set = s, analysis = paste0("age 65-79, all-cause, COV2, model: ", f), exposure = names(coef(m))[k], HR = exp(coef(m)[k]), lo = exp(confint(m)[k, 1]), hi = exp(confint(m)[k, 2]), n = nrow(d5), deaths = sum(d5$dead))
  }
  add(set = s, analysis = "correlation, age 65-79", exposure = "g_en vs g_fi", HR = cor(d5$g_en, d5$g_fi), lo = NA, hi = NA, n = nrow(d5), deaths = NA)
  out <- do.call(rbind, res); write.csv(out, paste0("out/t_assoc_", s, ".csv"), row.names = FALSE); cat(s, "done\n")
}
