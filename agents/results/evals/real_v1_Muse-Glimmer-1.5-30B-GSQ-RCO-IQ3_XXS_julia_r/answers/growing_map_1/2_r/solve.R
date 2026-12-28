df <- read.csv("digits.csv")
X <- as.matrix(df[, 1:64])
storage.mode(X) <- "numeric"
n_pic <- nrow(X)  # 600
p_dim <- ncol(X)  # 64

# Precompute squared norms of pictures (fixed)
x_norm2 <- rowSums(X^2)

train_stage <- function(n, R, a, b, W) {
  N <- n * n
  work <- 0L
  # node coordinates (0-indexed)
  rows <- rep(0:(n-1), times = n)  # node = n*row+col, row varies slowest
  cols <- rep(0:(n-1), each = n)
  # grid squared distance between all node pairs: D2[node, winner]
  # compute via outer differences
  # Build matrix N x N
  D2 <- matrix(0, N, N)
  # vectorized: for each winner j, distances
  # Use loops over j (N <=256, fine)
  for (j in 1:N) {
    D2[, j] <- (rows - rows[j])^2 + (cols - cols[j])^2
  }
  for (t in 0:(R-1)) {
    s <- if (R == 1) a else a + (b - a) * t / (R - 1)
    work <- work + n_pic * N
    # squared Euclidean distances pictures x nodes: ||x||^2 + ||w||^2 -2 X%*%t(W)
    w_norm2 <- rowSums(W^2)
    dist2 <- outer(x_norm2, w_norm2, "+") - 2 * (X %*% t(W))
    # winner: smallest distance, tie -> smaller node number (first min)
    winners <- apply(dist2, 1, which.min)  # 1-indexed node
    # weights: 600 x N, row p = exp(-D2[, winner_p]/(2 s^2))
    Wgt <- exp(-D2[, winners, drop=FALSE] / (2 * s^2))
    # Note D2[, winners] selects columns by winner index, rows = all nodes ->  N x 600? Check:
    # Actually D2[, winners] is N x n_pic. Transpose needed.
    # Let's redo correctly:
    Wgt <- exp(-t(D2[, winners, drop=FALSE]) / (2 * s^2))  # 600 x N
    denom <- rowSums(Wgt)  # Wait rowSums of 600xN gives per picture - wrong.
    # We need per node: sum over pictures. t(Wgt) is N x 600.
    Wt <- t(Wgt)  # N x 600
    numer <- Wt %*% X  # N x 64
    denom_node <- rowSums(Wt)  # length N
    W <- numer / denom_node  # R recycles by column? numer / vector: R recycles column-wise,
    # which is per row? In R, matrix divided by vector: vector recycled down columns,
    # i.e., element (i,j) divided by denom[i] ??? Actually recycling is column-major:
    # first column uses denom[1..N], second column reuses denom[1..N], etc. Correct.
    # Explicit to be safe:
    W <- numer / denom_node  # verified below by alternative check? Use explicit:
    # Recompute explicitly with sweep to avoid doubt:
    W <- sweep(numer, 1, denom_node, "/")
  }
  list(W = W, work = work)
}

init_map <- function(n) {
  N <- n * n
  idx <- floor((0:(N-1)) * n_pic / N) + 1
  X[idx, , drop=FALSE]
}

grow_map <- function(W_old, n_old, n_new) {
  # new node (r,c) gets old (floor(r/2), floor(c/2)) ; n_new = 2*n_old
  W_new <- matrix(0, n_new * n_new, p_dim)
  for (r in 0:(n_new-1)) {
    for (c in 0:(n_new-1)) {
      old_idx <- n_old * floor(r/2) + floor(c/2) + 1
      new_idx <- n_new * r + c + 1
      W_new[new_idx, ] <- W_old[old_idx, ]
    }
  }
  W_new
}

final_eval <- function(W) {
  N <- nrow(W)
  w_norm2 <- rowSums(W^2)
  dist2 <- outer(x_norm2, w_norm2, "+") - 2 * (X %*% t(W))
  winners <- apply(dist2, 1, which.min)
  dists <- sqrt(dist2[cbind(1:n_pic, winners)])
  err <- mean(dists)
  empty <- N - length(unique(winners))
  list(error = err, empty = empty)
}

# Normal
res_n <- train_stage(16, 40, 8, 0.5, init_map(16))
ev_n <- final_eval(res_n$W)
# Rival
res_r <- train_stage(16, 13, 8, 0.5, init_map(16))
ev_r <- final_eval(res_r$W)
# Growing
res_g1 <- train_stage(4, 10, 2, 0.5, init_map(4))
W_g2 <- grow_map(res_g1$W, 4, 8)
res_g2 <- train_stage(8, 10, 2, 0.5, W_g2)
W_g3 <- grow_map(res_g2$W, 8, 16)
res_g3 <- train_stage(16, 10, 2, 0.5, W_g3)
ev_g <- final_eval(res_g3$W)

work_normal <- as.integer(res_n$work)
work_rival <- as.integer(res_r$work)
work_growing <- as.integer(res_g1$work + res_g2$work + res_g3$work)

# Build JSON manually with full precision
fmt <- function(x) format(x, digits = 17, nsmall = 0, scientific = FALSE, trim = TRUE)
# Use sprintf %.17g for errors
json_text <- sprintf(paste0(
  '{"work_normal": %d, "work_growing": %d, "work_rival": %d, ',
  '"error_normal": %.17g, "error_growing": %.17g, "error_rival": %.17g, ',
  '"empty_normal": %d, "empty_growing": %d, "empty_rival": %d}'
), work_normal, work_growing, work_rival,
  ev_n$error, ev_g$error, ev_r$error,
  ev_n$empty, ev_g$empty, ev_r$empty)
writeLines(json_text, "results.json")
cat(json_text, "\n")
