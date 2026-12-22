# The same result with the R code of the article's pipeline (movement_classification_v2026): kohonen::som,
# 1000 passes, 7 PAM super-clusters, 9 folds of children. The only change is the scaling of the features.
#
#   Rscript check.R <folder of movement_classification_v2026>
#
# Output of Dec 22, 2026 (3 seeds): check_R.txt. It was made in a cloud workspace without the package aweSOM;
# its random start was replaced by the same thing in base R, a draw of 25 segments with replacement.
args <- normalizePath(commandArgs(TRUE))
setwd(args[1])
for (f in c("article_metrics", "som_fits", "protocols", "bench")) source(file.path("R", paste0(f, ".R")))

if (length(args) > 1) {                      # features as csv files (rqa.csv ..., y.csv, child.csv)
  X <- lapply(setNames(names(FEATURE_SETS), names(FEATURE_SETS)), function(s) as.matrix(read.csv(file.path(args[2], paste0(s, ".csv")), header = FALSE)))
  y <- scan(file.path(args[2], "y.csv"), quiet = TRUE); child <- readLines(file.path(args[2], "child.csv"))
} else {                                     # the article's own file (95 MB, downloaded once)
  d <- article_data(get_article_rds()); X <- lapply(d$X, `[[`, "27"); y <- d$y7; child <- d$child
}

own_scale <- function(X, child) apply(X, 2, function(x) ave(x, child, FUN = scale))     # every child compared with itself

acc <- t(sapply(names(X), function(s) {
  Z <- own_scale(X[[s]], child)
  c(all_children = mean(sapply(1:3, function(k) eval_heldout(X[[s]], y, child, "kohonen", k)$heldout_super_acc)),
    itself = mean(sapply(1:3, function(k) eval_heldout(Z, y, child, "kohonen", k)$heldout_super_acc)))
}))
print(round(rbind(acc, mean = colMeans(acc)), 3))
