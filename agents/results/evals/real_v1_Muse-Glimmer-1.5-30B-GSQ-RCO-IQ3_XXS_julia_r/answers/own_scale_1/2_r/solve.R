df <- read.csv("movement.csv", check.names = FALSE, stringsAsFactors = FALSE)
# Ensure feature columns are numeric (columns 3..29)
X <- as.matrix(df[, 3:29, drop = FALSE])
storage.mode(X) <- "numeric"
child <- as.character(df$child)
task <- as.integer(df$task)

children_sorted <- sort(unique(child))
# Number from 0 in sorted order
child_index <- match(child, children_sorted) - 1L  # 0-based
fold <- child_index %% 9L

predict_centroid <- function(train_scaled, train_task, test_scaled) {
  tasks <- sort(unique(train_task))
  centroids <- matrix(NA_real_, nrow = length(tasks), ncol = ncol(train_scaled))
  for (k in seq_along(tasks)) {
    centroids[k, ] <- colMeans(train_scaled[train_task == tasks[k], , drop = FALSE])
  }
  preds <- integer(nrow(test_scaled))
  for (i in seq_len(nrow(test_scaled))) {
    best_task <- tasks[1]
    best_dist <- sum((test_scaled[i, ] - centroids[1, ])^2)
    for (k in 2:length(tasks)) {
      d <- sum((test_scaled[i, ] - centroids[k, ])^2)
      if (d < best_dist) {  # strictly smaller; ties keep smaller task (tasks ascending)
        best_dist <- d
        best_task <- tasks[k]
      }
    }
    preds[i] <- best_task
  }
  preds
}

# Own scaling: per child over all 8 recordings
X_own <- matrix(NA_real_, nrow = nrow(X), ncol = ncol(X))
for (ch in children_sorted) {
  idx <- which(child == ch)
  sub <- X[idx, , drop = FALSE]
  m <- colMeans(sub)
  s <- apply(sub, 2, sd)  # sample sd, n-1 denominator
  scaled <- matrix(0, nrow = nrow(sub), ncol = ncol(sub))
  for (j in seq_len(ncol(sub))) {
    if (is.na(s[j]) || s[j] == 0) {
      scaled[, j] <- 0
    } else {
      scaled[, j] <- (sub[, j] - m[j]) / s[j]
    }
  }
  X_own[idx, ] <- scaled
}

pred_common <- integer(nrow(X))
pred_own <- integer(nrow(X))

for (f in 0:8) {
  test_idx <- which(fold == f)
  train_idx <- which(fold != f)
  # Common scaling from training recordings only
  train_sub <- X[train_idx, , drop = FALSE]
  m <- colMeans(train_sub)
  s <- apply(train_sub, 2, sd)
  # Guard: if sd 0 or NA, scaled 0? Spec does not state for common; but handle safely
  X_common_train <- matrix(0, nrow = length(train_idx), ncol = ncol(X))
  X_common_test <- matrix(0, nrow = length(test_idx), ncol = ncol(X))
  for (j in seq_len(ncol(X))) {
    if (!is.na(s[j]) && s[j] != 0) {
      X_common_train[, j] <- (train_sub[, j] - m[j]) / s[j]
      X_common_test[, j] <- (X[test_idx, j] - m[j]) / s[j]
    } else {
      X_common_train[, j] <- 0
      X_common_test[, j] <- 0
    }
  }
  pred_common[test_idx] <- predict_centroid(X_common_train, task[train_idx], X_common_test)
  # Own scaling: use precomputed X_own for both
  pred_own[test_idx] <- predict_centroid(X_own[train_idx, , drop = FALSE], task[train_idx], X_own[test_idx, , drop = FALSE])
}

right_common <- sum(pred_common == task)
right_own <- sum(pred_own == task)

# Per-child correct counts
correct_common_per_child <- sapply(children_sorted, function(ch) sum(pred_common[child == ch] == task[child == ch]))
correct_own_per_child <- sapply(children_sorted, function(ch) sum(pred_own[child == ch] == task[child == ch]))
children_better <- sum(correct_own_per_child > correct_common_per_child)
children_worse <- sum(correct_own_per_child < correct_common_per_child)

# mixed_up: common scale, incorrect only, unordered pair
counts <- list()
for (i in seq_len(nrow(X))) {
  if (pred_common[i] != task[i]) {
    a <- min(task[i], pred_common[i])
    b <- max(task[i], pred_common[i])
    key <- paste(a, b, sep = "-")
    if (is.null(counts[[key]])) counts[[key]] <- list(a = a, b = b, n = 1L) else counts[[key]]$n <- counts[[key]]$n + 1L
  }
}
# Choose max count, tie smaller first, then smaller second
best <- NULL
for (entry in counts) {
  if (is.null(best) || entry$n > best$n || (entry$n == best$n && (entry$a < best$a || (entry$a == best$a && entry$b < best$b)))) {
    best <- entry
  }
}
mixed_up <- as.integer(c(best$a, best$b, best$n))

# Write results.json manually to preserve exact integers
json <- sprintf('{"right_common": %d, "right_own": %d, "children_better": %d, "children_worse": %d, "mixed_up": [%d, %d, %d]}',
                right_common, right_own, children_better, children_worse, mixed_up[1], mixed_up[2], mixed_up[3])
writeLines(json, "results.json")
cat(json, "\n")
