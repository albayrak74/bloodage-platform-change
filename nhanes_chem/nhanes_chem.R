# Correct NHANES standard biochemistry results from 2017 onward to the level of 2015-2016 (Beckman DxC 660i).
# Same methods and coefficients as nhanes_chem.py. Usage:
#   source("nhanes_chem.R"); new <- correct_nhanes(df, cycle = "2017-2018")
# The adolescent steps are estimates for group means and shares, not for the results of single persons.
correct_nhanes <- function(df, cycle, method = "recommended", coef_file = "coefficients.csv") {
  cycles <- c("2017-2018" = "cobas6000", "2017-2020" = "cobas6000", "2021-2023" = "cobas8000")
  if (!cycle %in% names(cycles)) stop("cycle must be one of: ", paste(names(cycles), collapse = ", "))
  method <- match.arg(method, c("recommended", "equations", "published", "adolescent"))
  k <- read.csv(coef_file, stringsAsFactors = FALSE); electrolytes <- c("LBXSNASI", "LBXSKSI", "LBXSCLSI", "LBXSC3SI")
  present <- intersect(k$variable, names(df))
  if (length(present) == 0) stop("no chemistry variable found (expected names such as LBXSAL)")
  if (any(grepl("^LBDS.*SI$", names(df)))) warning("columns in SI units (LBDS...SI) are not corrected")
  for (v in present) {
    c <- k[k$variable == v, ]; x <- as.numeric(df[[v]])
    if (method == "recommended" && cycles[[cycle]] == "cobas8000" && !(v %in% electrolytes) && !is.na(c$eq2021_slope))
      x <- (x - c$eq2021_intercept) / c$eq2021_slope
    if (method != "adolescent" && !is.na(c$eq2017_slope)) {
      x <- if (c$eq2017_scale == "log10") 10^(c$eq2017_slope * log10(pmax(x, 0.1)) + c$eq2017_intercept) else c$eq2017_slope * x + c$eq2017_intercept
    } else if (method == "published") { x <- x / (1 + c$published_diff_pct / 100)
    } else if (method %in% c("adolescent", "recommended")) { x <- if (c$adolescent_form == "divide") x / c$adolescent_step else x - c$adolescent_step }
    df[[v]] <- x
  }
  df
}
