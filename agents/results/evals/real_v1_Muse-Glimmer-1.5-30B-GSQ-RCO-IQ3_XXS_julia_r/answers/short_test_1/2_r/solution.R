df <- read.csv("movement.csv", check.names=FALSE, stringsAsFactors=FALSE)
# columns: child, task, then 27 features
stopifnot(nrow(df)==432, ncol(df)==29)
child_names <- sort(unique(df$child))
stopifnot(length(child_names)==54)
child_num <- match(df$child, child_names) - 1L  # 0-based
fold_of_child <- child_num %% 9L
fold_of_name <- (0:53) %% 9L
X <- as.matrix(df[, 3:29, drop=FALSE])
storage.mode(X) <- "double"
task_vec <- as.integer(df$task)
stopifnot(all(task_vec >= 1 & task_vec <= 7))

# Helper: scale rows grouped: given indices, per-group scaling? For training own:
# scale each child separately using its 8 rows
scale_by_child <- function(rows_idx) {
  # rows_idx: integer vector of row indices belonging to one child
  sub <- X[rows_idx, , drop=FALSE]
  mu <- colMeans(sub)
  # sample sd denominator n-1
  n <- nrow(sub)
  sdv <- rep(0, ncol(sub))
  if (n > 1) {
    # sd() in R uses n-1
    sdv <- apply(sub, 2, sd)
  }
  out <- matrix(0, nrow=n, ncol=ncol(sub))
  nonzero <- sdv != 0
  out[, nonzero] <- sweep(sub[, nonzero, drop=FALSE], 2, mu[nonzero], "-") / rep(sdv[nonzero], each=n) # careful: sweep then divide columns
  # The above division: rep(sdv, each=n) matches column-major order of matrix? Matrix stored column-major, vector recycling column-major works.
  # But safer recompute explicitly:
  out <- matrix(0, nrow=n, ncol=ncol(sub))
  for (j in which(nonzero)) {
    out[, j] <- (sub[, j] - mu[j]) / sdv[j]
  }
  out
}

# Precompute prototypes per fold for own scale
prototypes_own <- vector("list", 9)
for (f in 0:8) {
  # training rows: child fold != f
  train_rows <- which(fold_of_child != f)
  # scale each training child individually
  scaled_train <- matrix(0, nrow=length(train_rows), ncol=27)
  # map row position in train_rows
  for (cn in child_names[fold_of_name != f]) {
    idx <- which(df$child == cn)
    sc <- scale_by_child(idx)
    pos <- match(idx, train_rows)
    scaled_train[pos, ] <- sc
  }
  proto <- matrix(0, nrow=7, ncol=27)
  for (t in 1:7) {
    proto[t, ] <- colMeans(scaled_train[task_vec[train_rows] == t, , drop=FALSE])
  }
  prototypes_own[[f+1]] <- proto
}

# Classification helper: given scaled matrix (k x 27) and proto (7x27), return predicted tasks (smaller on tie)
predict_tasks <- function(sc, proto) {
  # squared Euclidean distances, tie -> smaller task: use which.min (first)
  preds <- integer(nrow(sc))
  for (i in seq_len(nrow(sc))) {
    row_i <- sc[i, ]
    d2 <- apply(proto, 1, function(p) sum((p - row_i)^2))
    preds[i] <- which.min(d2)  # first minimum = smaller task
  }
  preds
}

# Own scale enumeration
counts_correct <- integer(7) # index k-2+1
counts_total <- integer(7)
for (cn in child_names) {
  f <- fold_of_name[match(cn, child_names)]
  proto <- prototypes_own[[f+1]]
  idx <- which(df$child == cn)  # 8 rows, order as in file
  stopifnot(length(idx)==8)
  for (k in 2:8) {
    combos <- combn(8, k, simplify=TRUE)  # columns are combos (indices into idx)
    # combn returns matrix  k x ncomb
    for (cc in seq_len(ncol(combos))) {
      sel <- idx[combos[, cc]]
      sc <- scale_by_child(sel)
      preds <- predict_tasks(sc, proto)
      correct <- sum(preds == task_vec[sel])
      counts_correct[k-1] <- counts_correct[k-1] + correct  # k=2 -> index1
      counts_total[k-1] <- counts_total[k-1] + k
    }
  }
}
# Note: counts_correct indexing: k-1 gives 1..7 correct for k=2..8
share_own <- counts_correct / counts_total
right_with_3 <- counts_correct[2]  # k=3

# Common scale
correct_common <- 0L
for (f in 0:8) {
  train_rows <- which(fold_of_child != f)
  sub <- X[train_rows, , drop=FALSE]
  mu <- colMeans(sub)
  sdv <- apply(sub, 2, sd)  # sample sd, denominator 383
  scaled_train <- matrix(0, nrow=nrow(sub), ncol=27)
  for (j in seq_len(27)) {
    if (sdv[j] != 0) scaled_train[, j] <- (sub[, j] - mu[j]) / sdv[j]
  }
  proto <- matrix(0, nrow=7, ncol=27)
  for (t in 1:7) {
    proto[t, ] <- colMeans(scaled_train[task_vec[train_rows] == t, , drop=FALSE])
  }
  test_rows <- which(fold_of_child == f)
  sub_test <- X[test_rows, , drop=FALSE]
  scaled_test <- matrix(0, nrow=nrow(sub_test), ncol=27)
  for (j in seq_len(27)) {
    if (sdv[j] != 0) scaled_test[, j] <- (sub_test[, j] - mu[j]) / sdv[j]
  }
  preds <- predict_tasks(scaled_test, proto)
  correct_common <- correct_common + sum(preds == task_vec[test_rows])
}
share_common <- correct_common / 432

# enough
enough <- NA_integer_
for (ki in 2:8) {
  if (all(share_own[(ki-1):7] > share_common)) { enough <- ki; break }
}
if (is.na(enough)) enough <- NA

# Write results.json manually with high precision
fmt_num <- function(x) sprintf("%.17g", x)
share_str <- paste(paste0(fmt_num(share_own)), collapse=",")
json <- sprintf('{"share_own":[%s],"share_common":%s,"enough":%s,"right_with_3":%d}',
                share_str, fmt_num(share_common),
                ifelse(is.na(enough), "null", as.character(enough)),
                as.integer(right_with_3))
cat(json, "\n", file="results.json")
cat("counts_correct:", counts_correct, "\n")
cat("counts_total:", counts_total, "\n")
cat("share_own:", share_own, "\n")
cat("correct_common:", correct_common, " share_common:", share_common, "\n")
cat("enough:", enough, " right_with_3:", right_with_3, "\n")
