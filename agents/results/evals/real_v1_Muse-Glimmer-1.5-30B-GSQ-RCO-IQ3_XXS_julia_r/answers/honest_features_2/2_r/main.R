df <- read.csv("movement.csv", check.names = FALSE, stringsAsFactors = FALSE)
child <- as.character(df[[1]])
task <- as.integer(df[[2]])
# Features are columns 3..29, in file order 0..26
Xraw <- as.matrix(df[, 3:29, drop = FALSE])
storage.mode(Xraw) <- "numeric"
n <- nrow(Xraw)
p <- ncol(Xraw)  # 27
stopifnot(n == 432L, p == 27L)

# Scaling per child using all 8 recordings of that child
X <- matrix(0, nrow = n, ncol = p)
uniq_children <- unique(child)
for (ch in uniq_children) {
  idx <- which(child == ch)
  stopifnot(length(idx) == 8L)
  sub <- Xraw[idx, , drop = FALSE]
  m <- colMeans(sub)
  s <- apply(sub, 2, sd)  # n-1 denominator
  for (j in seq_len(p)) {
    if (is.na(s[j]) || s[j] == 0) {
      X[idx, j] <- 0
    } else {
      X[idx, j] <- (sub[, j] - m[j]) / s[j]
    }
  }
}

# Evaluate a feature set (R 1-based indices) on a group partitioned into 8 parts.
# Returns total correct over the 8 parts.
# Precomputed sums structure is passed via environment / global variables for a group.
evaluate_group <- function(feats_R, part_of_row, row_task, Xmat,
                           sum_part_task, count_part_task, sum_total_task, count_total_task) {
  # feats_R: integer vector (1-based), non-empty
  k <- length(feats_R)
  Xs <- Xmat[, feats_R, drop = FALSE]
  total_correct <- 0L
  for (part in 0:7) {
    # centroids: 7 x k
    # sum_total_task is 7 x p, sum_part_task is 8 x 7 x p (part index part+1)
    # counts: total 7, part 7
    train_sum <- sum_total_task - sum_part_task[part + 1, , ]
    train_cnt <- count_total_task - count_part_task[part + 1, ]
    # train_sum dims 7 x p, take feats
    # Dividing a 7 x k matrix by a length-7 vector recycles down each column,
    # so each row is divided by its own count, as required.
    cents <- train_sum[, feats_R, drop = FALSE] / train_cnt
    test_idx <- which(part_of_row == part)
    if (length(test_idx) == 0L) next
    Xt <- Xs[test_idx, , drop = FALSE]
    # squared distances
    d2 <- rowSums(Xt * Xt) + matrix(rowSums(cents * cents), nrow = nrow(Xt), ncol = 7, byrow = TRUE) - 2 * Xt %*% t(cents)
    pred <- apply(d2, 1, which.min)  # first minimum = smallest task
    total_correct <- total_correct + sum(pred == row_task[test_idx])
  }
  return(total_correct)
}

# Build group structures for a set of children (names), sorted.
build_group <- function(child_names) {
  sorted_names <- sort(child_names)
  # map child -> part (j mod 8, j 0-based)
  part_map <- setNames(as.integer((seq_along(sorted_names) - 1L) %% 8L), sorted_names)
  row_idx <- which(child %in% sorted_names)
  part_of_row <- as.integer(part_map[child[row_idx]])
  row_task <- task[row_idx]
  Xmat <- X[row_idx, , drop = FALSE]
  # sum_part_task: 8 x 7 x p ; count_part_task: 8 x 7
  sum_part_task <- array(0, dim = c(8, 7, p))
  count_part_task <- matrix(0L, nrow = 8, ncol = 7)
  for (part in 0:7) {
    for (tt in 1:7) {
      idx <- which(part_of_row == part & row_task == tt)
      count_part_task[part + 1, tt] <- length(idx)
      if (length(idx) > 0L) {
        sum_part_task[part + 1, tt, ] <- colSums(Xmat[idx, , drop = FALSE])
      }
    }
  }
  sum_total_task <- matrix(0, nrow = 7, ncol = p)
  count_total_task <- integer(7)
  for (tt in 1:7) {
    idx <- which(row_task == tt)
    count_total_task[tt] <- length(idx)
    if (length(idx) > 0L) {
      sum_total_task[tt, ] <- colSums(Xmat[idx, , drop = FALSE])
    }
  }
  list(sorted_names = sorted_names, row_idx = row_idx, part_of_row = part_of_row,
       row_task = row_task, Xmat = Xmat, sum_part_task = sum_part_task,
       count_part_task = count_part_task, sum_total_task = sum_total_task,
       count_total_task = count_total_task)
}

select_features <- function(child_names) {
  g <- build_group(child_names)
  chosen_R <- integer(0)
  for (iter in 1:5) {
    best_score <- -1L
    best_feat <- NA_integer_
    for (f in 1:p) {
      if (f %in% chosen_R) next
      cand <- c(chosen_R, f)
      score <- evaluate_group(cand, g$part_of_row, g$row_task, g$Xmat,
                              g$sum_part_task, g$count_part_task,
                              g$sum_total_task, g$count_total_task)
      if (score > best_score) {
        best_score <- score
        best_feat <- f
      }
    }
    chosen_R <- c(chosen_R, best_feat)
  }
  chosen_R - 1L  # convert to 0-based feature numbers
}

# Evaluate a fixed feature set on test children using training children for centroids.
predict_with_features <- function(train_children, test_children, feats_R) {
  train_idx <- which(child %in% train_children)
  test_idx <- which(child %in% test_children)
  # centroids per task from train
  cents <- matrix(0, nrow = 7, ncol = length(feats_R))
  for (tt in 1:7) {
    idx <- train_idx[task[train_idx] == tt]
    stopifnot(length(idx) > 0L)
    cents[tt, ] <- colMeans(X[idx, feats_R, drop = FALSE])
  }
  Xt <- X[test_idx, feats_R, drop = FALSE]
  d2 <- rowSums(Xt * Xt) + matrix(rowSums(cents * cents), nrow = nrow(Xt), ncol = 7, byrow = TRUE) - 2 * Xt %*% t(cents)
  pred <- apply(d2, 1, which.min)
  sum(pred == task[test_idx])
}

all_children_sorted <- sort(unique(child))
stopifnot(length(all_children_sorted) == 54L)
fold_of_child <- setNames(as.integer((seq_along(all_children_sorted) - 1L) %% 9L), all_children_sorted)

# Convenient: select once with all 54
features_all <- select_features(all_children_sorted)
cat("features_all:", paste(features_all, collapse = ","), "\n")

# Honest folds
features_per_fold <- list()
right_honest <- 0L
for (fold in 0:8) {
  test_children <- all_children_sorted[fold_of_child[all_children_sorted] == fold]
  train_children <- all_children_sorted[fold_of_child[all_children_sorted] != fold]
  feats <- select_features(train_children)
  features_per_fold[[fold + 1]] <- feats
  cat(sprintf("fold %d features: %s\n", fold, paste(feats, collapse = ",")))
  right_honest <- right_honest + predict_with_features(train_children, test_children, feats + 1L)
}
cat("right_honest:", right_honest, "\n")

# Convenient evaluation with same folds
right_convenient <- 0L
for (fold in 0:8) {
  test_children <- all_children_sorted[fold_of_child[all_children_sorted] == fold]
  train_children <- all_children_sorted[fold_of_child[all_children_sorted] != fold]
  right_convenient <- right_convenient + predict_with_features(train_children, test_children, features_all + 1L)
}
cat("right_convenient:", right_convenient, "\n")

# always_chosen: features present in all 9 folds
common <- features_per_fold[[1]]
for (i in 2:9) {
  common <- intersect(common, features_per_fold[[i]])
}
always_chosen <- length(common)
cat("always_chosen:", always_chosen, " common:", paste(common, collapse = ","), "\n")

res <- list(
  right_honest = as.integer(right_honest),
  right_convenient = as.integer(right_convenient),
  features_all = as.integer(features_all),
  features_fold_0 = as.integer(features_per_fold[[1]]),
  always_chosen = as.integer(always_chosen)
)
# Write JSON manually to preserve exact integers
json_escape <- function() {}
write_lines <- c(
  "{",
  sprintf('  "right_honest": %d,', res$right_honest),
  sprintf('  "right_convenient": %d,', res$right_convenient),
  sprintf('  "features_all": [%s],', paste(res$features_all, collapse = ", ")),
  sprintf('  "features_fold_0": [%s],', paste(res$features_fold_0, collapse = ", ")),
  sprintf('  "always_chosen": %d', res$always_chosen),
  "}"
)
writeLines(write_lines, "results.json")
cat(readLines("results.json"), sep = "\n")
