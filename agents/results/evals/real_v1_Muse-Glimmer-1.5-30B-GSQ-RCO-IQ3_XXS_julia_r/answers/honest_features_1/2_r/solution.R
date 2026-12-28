df <- read.csv("movement.csv", check.names=FALSE, stringsAsFactors=FALSE)
# columns: 1 child, 2 task, 3..29 features (27)
child_names <- df$child
tasks <- df$task
X_raw <- as.matrix(df[, 3:29, drop=FALSE])
storage.mode(X_raw) <- "numeric"
n <- nrow(df)
p <- ncol(X_raw)

# Scaling per child using all 8 recordings of that child
X <- matrix(0, n, p)
for (nm in unique(child_names)) {
  idx <- which(child_names == nm)
  sub <- X_raw[idx, , drop=FALSE]
  m <- colMeans(sub)
  s <- apply(sub, 2, function(v) sd(v))  # n-1 denominator
  scaled <- matrix(0, length(idx), p)
  for (j in 1:p) {
    if (s[j] != 0) {
      scaled[, j] <- (sub[, j] - m[j]) / s[j]
    } else {
      scaled[, j] <- 0
    }
  }
  X[idx, ] <- scaled
}

# Sorted child names lexicographically ascending
sorted_children <- sort(unique(child_names))
# Map each row to child index in sorted order (1-based for R)
row_child_idx <- match(child_names, sorted_children)

# Function: accuracy of a feature set under inner 8-part CV for a given group
# group_children: character vector (will be sorted inside)
accuracy_inner <- function(group_children, feats) {
  gc <- sort(group_children)
  # part assignment by position in sorted group
  pos_of_child <- match(gc, sorted_children)  # not needed
  # For each row, determine if its child is in group and its part
  # Build lookup: child name -> part
  part_map <- setNames(0:(length(gc)-1) %% 8, gc)
  row_part <- sapply(child_names, function(nm) {
    if (nm %in% gc) part_map[[nm]] else NA_integer_
  })
  # Precompute row indices in group
  in_group <- !is.na(row_part)
  total_correct <- 0L
  if (length(feats) == 0) return(0L)
  feat_idx <- feats + 1L  # R 1-based
  for (part in 0:7) {
    test_idx <- which(in_group & row_part == part)
    train_idx <- which(in_group & row_part != part)
    if (length(test_idx) == 0 || length(train_idx) == 0) next
    # class means for tasks 1..7
    means <- matrix(NA_real_, 7, length(feats))
    for (t in 1:7) {
      sel <- train_idx[tasks[train_idx] == t]
      if (length(sel) > 0) {
        means[t, ] <- colMeans(X[sel, feat_idx, drop=FALSE])
      }
    }
    for (i in test_idx) {
      dists <- numeric(7)
      for (t in 1:7) {
        if (is.na(means[t, 1])) {
          dists[t] <- Inf
        } else {
          dists[t] <- sqrt(sum((X[i, feat_idx] - means[t, ]) ^ 2))
        }
      }
      pred <- which.min(dists)  # smallest task on tie (first min)
      if (pred == tasks[i]) total_correct <- total_correct + 1L
    }
  }
  total_correct
}

# Greedy selection of 5 features for a group
greedy_select <- function(group_children) {
  chosen <- integer()
  for (iter in 1:5) {
    best_score <- -1L
    best_feat <- NA_integer_
    for (f in 0:(p-1)) {
      if (f %in% chosen) next
      score <- accuracy_inner(group_children, c(chosen, f))
      if (score > best_score) {
        best_score <- score
        best_feat <- f
      }
    }
    chosen <- c(chosen, best_feat)
  }
  chosen
}

# Evaluate test children using train children and given features
evaluate_fold <- function(train_children, test_children, feats) {
  feat_idx <- feats + 1L
  train_idx <- which(child_names %in% train_children)
  test_idx <- which(child_names %in% test_children)
  means <- matrix(NA_real_, 7, length(feats))
  for (t in 1:7) {
    sel <- train_idx[tasks[train_idx] == t]
    if (length(sel) > 0) means[t, ] <- colMeans(X[sel, feat_idx, drop=FALSE])
  }
  correct <- 0L
  for (i in test_idx) {
    dists <- numeric(7)
    for (t in 1:7) {
      if (is.na(means[t, 1])) dists[t] <- Inf else dists[t] <- sqrt(sum((X[i, feat_idx] - means[t, ]) ^ 2))
    }
    if (which.min(dists) == tasks[i]) correct <- correct + 1L
  }
  correct
}

# Convenient: choose once with all 54
features_all <- greedy_select(sorted_children)

# Honest folds
right_honest <- 0L
fold_features <- list()
for (fold in 0:8) {
  fold_children <- sorted_children[(0:(length(sorted_children)-1) %% 9) == fold]
  train_children <- setdiff(sorted_children, fold_children)
  feats <- greedy_select(train_children)
  fold_features[[fold + 1L]] <- feats
  right_honest <- right_honest + evaluate_fold(train_children, fold_children, feats)
}

# Convenient evaluation with same 9 folds
right_convenient <- 0L
for (fold in 0:8) {
  fold_children <- sorted_children[(0:(length(sorted_children)-1) %% 9) == fold]
  train_children <- setdiff(sorted_children, fold_children)
  right_convenient <- right_convenient + evaluate_fold(train_children, fold_children, features_all)
}

features_fold_0 <- fold_features[[1]]

# Intersection of 9 sets
always_chosen <- length(Reduce(intersect, lapply(fold_features, function(v) as.integer(v))))

# Write results.json manually (preserve integers, arrays)
fmt_int_vec <- function(v) paste(as.integer(v), collapse=",")
json_text <- sprintf(
  '{"right_honest": %d, "right_convenient": %d, "features_all": [%s], "features_fold_0": [%s], "always_chosen": %d}',
  right_honest, right_convenient, fmt_int_vec(features_all), fmt_int_vec(features_fold_0), always_chosen
)
writeLines(json_text, "results.json")
cat(json_text, "\n")
