df <- read.csv("movement.csv", check.names = FALSE, stringsAsFactors = FALSE)

child_names <- sort(unique(df$child))
child_index <- match(df$child, child_names) - 1L  # 0-based
fold <- child_index %% 9L

tasks <- sort(unique(df$task))
stopifnot(length(tasks) == 7, length(child_names) == 54, nrow(df) == 432)

X <- as.matrix(df[, 3:ncol(df), drop = FALSE])
storage.mode(X) <- "double"
stopifnot(ncol(X) == 27)

predict_nearest <- function(Xtest, centroids, tasks) {
  # centroids: matrix rows = tasks in ascending order
  preds <- integer(nrow(Xtest))
  for (i in seq_len(nrow(Xtest))) {
    best_dist <- Inf
    best_task <- tasks[1]
    for (k in seq_along(tasks)) {
      d <- sqrt(sum((Xtest[i, ] - centroids[k, ])^2))
      if (d < best_dist) {
        best_dist <- d
        best_task <- tasks[k]
      }
    }
    preds[i] <- best_task
  }
  preds
}

# ---- Own scaling (per child, all 8 recordings of that child) ----
X_own <- matrix(0, nrow = nrow(X), ncol = ncol(X))
for (ci in seq_along(child_names)) {
  rows <- which(df$child == child_names[ci])
  stopifnot(length(rows) == 8)
  for (j in seq_len(ncol(X))) {
    vals <- X[rows, j]
    m <- mean(vals)
    s <- sd(vals)  # n-1 denominator
    if (s == 0 || is.na(s)) {
      X_own[rows, j] <- 0
    } else {
      X_own[rows, j] <- (vals - m) / s
    }
  }
}

pred_common <- integer(nrow(df))
pred_own <- integer(nrow(df))

for (f in 0:8) {
  train_idx <- which(fold != f)
  test_idx <- which(fold == f)

  # Common scaling from training only
  mu <- colMeans(X[train_idx, , drop = FALSE])
  sds <- apply(X[train_idx, , drop = FALSE], 2, sd)  # n-1
  # sd should not be 0 presumably; handle anyway
  X_common_train <- matrix(0, nrow = length(train_idx), ncol = ncol(X))
  X_common_test <- matrix(0, nrow = length(test_idx), ncol = ncol(X))
  for (j in seq_len(ncol(X))) {
    if (sds[j] == 0 || is.na(sds[j])) {
      X_common_train[, j] <- 0
      X_common_test[, j] <- 0
    } else {
      X_common_train[, j] <- (X[train_idx, j] - mu[j]) / sds[j]
      X_common_test[, j] <- (X[test_idx, j] - mu[j]) / sds[j]
    }
  }

  # Centroids common
  cent_common <- matrix(0, nrow = length(tasks), ncol = ncol(X))
  for (k in seq_along(tasks)) {
    rows <- train_idx[df$task[train_idx] == tasks[k]]
    # use scaled training rows corresponding
    sel <- which(df$task[train_idx] == tasks[k])
    cent_common[k, ] <- colMeans(X_common_train[sel, , drop = FALSE])
  }
  pred_common[test_idx] <- predict_nearest(X_common_test, cent_common, tasks)

  # Own scaling centroids
  cent_own <- matrix(0, nrow = length(tasks), ncol = ncol(X))
  for (k in seq_along(tasks)) {
    sel <- which(df$task[train_idx] == tasks[k])
    cent_own[k, ] <- colMeans(X_own[train_idx[sel], , drop = FALSE])
  }
  pred_own[test_idx] <- predict_nearest(X_own[test_idx, , drop = FALSE], cent_own, tasks)
}

right_common <- sum(pred_common == df$task)
right_own <- sum(pred_own == df$task)

# Per child counts
correct_common_child <- integer(length(child_names))
correct_own_child <- integer(length(child_names))
for (ci in seq_along(child_names)) {
  rows <- which(df$child == child_names[ci])
  correct_common_child[ci] <- sum(pred_common[rows] == df$task[rows])
  correct_own_child[ci] <- sum(pred_own[rows] == df$task[rows])
}
children_better <- sum(correct_own_child > correct_common_child)
children_worse <- sum(correct_own_child < correct_common_child)

# Mixed up common: unordered distinct pairs
pair_counts <- list()
best_pair <- NULL
best_count <- -1L
for (a in tasks) {
  for (b in tasks) {
    if (a >= b) next
    cnt <- sum((df$task == a & pred_common == b) | (df$task == b & pred_common == a))
    if (cnt > best_count || (cnt == best_count && (is.null(best_pair) || a < best_pair[1] || (a == best_pair[1] && b < best_pair[2])))) {
      best_count <- cnt
      best_pair <- c(a, b, cnt)
    }
  }
}

# Write results.json manually, integers
txt <- sprintf('{"right_common": %d, "right_own": %d, "children_better": %d, "children_worse": %d, "mixed_up": [%d, %d, %d]}',
               right_common, right_own, children_better, children_worse, best_pair[1], best_pair[2], best_pair[3])
writeLines(txt, "results.json")
cat(txt, "\n")
