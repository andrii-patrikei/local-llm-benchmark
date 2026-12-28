df <- read.csv("movement.csv", check.names = FALSE, stringsAsFactors = FALSE)
child <- as.character(df$child)
task <- as.integer(df$task)
X <- as.matrix(df[, 3:ncol(df)])
storage.mode(X) <- "numeric"
stopifnot(ncol(X) == 27, nrow(X) == 432)

scale_mat <- function(M) {
  n <- nrow(M)
  if (n == 1) {
    return(matrix(0, nrow = 1, ncol = ncol(M)))
  }
  m <- colMeans(M)
  # sample sd with denominator n-1
  centered <- sweep(M, 2, m)
  s <- sqrt(colSums(centered^2) / (n - 1))
  out <- matrix(0, nrow = n, ncol = ncol(M))
  nz <- s != 0
  out[, nz] <- centered[, nz] / rep(s[nz], each = n)
  out
}

classify <- function(scaled, proto) {
  # proto: 7 x 27, rows tasks 1..7
  # return predicted task for each row, tie -> smallest task (which.min picks first)
  d2 <- matrix(0, nrow = nrow(scaled), ncol = 7)
  for (t in 1:7) {
    diff <- scaled - matrix(proto[t, ], nrow = nrow(scaled), ncol = ncol(scaled), byrow = TRUE)
    d2[, t] <- rowSums(diff^2)
  }
  apply(d2, 1, which.min)
}

children_sorted <- sort(unique(child))
child_index <- match(child, children_sorted) # 1-based; number = index-1
fold <- (child_index - 1) %% 9

# Pre-store rows per child in file order
rows_by_child <- lapply(children_sorted, function(nm) which(child == nm))

correct_own <- integer(7)  # k=2..8
total_own <- integer(7)
correct_common <- 0L
total_common <- 0L

for (f in 0:8) {
  train_children <- children_sorted[(seq_along(children_sorted) - 1) %% 9 != f]
  test_children <- children_sorted[(seq_along(children_sorted) - 1) %% 9 == f]

  # Own-scale prototypes
  train_scaled_list <- lapply(train_children, function(nm) scale_mat(X[which(child == nm), , drop = FALSE]))
  train_tasks <- unlist(lapply(train_children, function(nm) task[which(child == nm)]))
  train_scaled <- do.call(rbind, train_scaled_list)
  proto_own <- matrix(0, nrow = 7, ncol = 27)
  for (t in 1:7) {
    proto_own[t, ] <- colMeans(train_scaled[train_tasks == t, , drop = FALSE])
  }

  # Common-scale prototypes
  train_rows <- unlist(lapply(train_children, function(nm) which(child == nm)))
  train_scaled_common <- scale_mat(X[train_rows, , drop = FALSE])
  proto_common <- matrix(0, nrow = 7, ncol = 27)
  for (t in 1:7) {
    proto_common[t, ] <- colMeans(train_scaled_common[task[train_rows] == t, , drop = FALSE])
  }

  # Common: test children scaled with training mean/sd (global)
  # scale_mat on a single test row would be wrong; need global scaling.
  # Compute global mean/sd once:
  m_glob <- colMeans(X[train_rows, , drop = FALSE])
  centered <- sweep(X[train_rows, , drop = FALSE], 2, m_glob)
  s_glob <- sqrt(colSums(centered^2) / (length(train_rows) - 1))
  for (nm in test_children) {
    idx <- which(child == nm)
    scaled_test <- matrix(0, nrow = length(idx), ncol = 27)
    nz <- s_glob != 0
    scaled_test[, nz] <- sweep(X[idx, , drop = FALSE], 2, m_glob[nz]) / rep(s_glob[nz], each = length(idx))
    pred <- classify(scaled_test, proto_common)
    correct_common <- correct_common + sum(pred == task[idx])
    total_common <- total_common + length(idx)
  }

  # Own: every test child, every k, every combination
  for (nm in test_children) {
    idx <- rows_by_child[[match(nm, children_sorted)]]
    Xt <- X[idx, , drop = FALSE]
    tt <- task[idx]
    for (k in 2:8) {
      combos <- combn(8, k, simplify = TRUE)  # columns are combos (positions)
      for (ci in seq_len(ncol(combos))) {
        pos <- combos[, ci]
        scaled <- scale_mat(Xt[pos, , drop = FALSE])
        pred <- classify(scaled, proto_own)
        correct_own[k - 1] <- correct_own[k - 1] + sum(pred == tt[pos])
        total_own[k - 1] <- total_own[k - 1] + k
      }
    }
  }
}

share_own <- correct_own / total_own
share_common <- correct_common / total_common

enough <- 9L
for (k in 2:8) {
  if (all(share_own[(k - 1):7] > share_common)) {
    enough <- k
    break
  }
}

# JSON output, full precision via sprintf with 17 significant digits
fmt_num <- function(x) sprintf("%.17g", x)
share_own_str <- paste(sapply(share_own, fmt_num), collapse = ",")
json <- sprintf('{"share_own": [%s], "share_common": %s, "enough": %d, "right_with_3": %d}',
                share_own_str, fmt_num(share_common), enough, correct_own[2])
writeLines(json, "results.json")
cat(json, "\n")
cat("correct_own:", correct_own, "\n")
cat("total_own:", total_own, "\n")
cat("common:", correct_common, "/", total_common, "\n")
