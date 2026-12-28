df <- read.csv("digits.csv", check.names = FALSE)
X <- as.matrix(df[, 1:64])
storage.mode(X) <- "double"
n_pic <- nrow(X)  # 600
n_feat <- ncol(X) # 64
stopifnot(n_pic == 600, n_feat == 64)

# Squared Euclidean distances X (pics x feat) vs W (nodes x feat)
# Returns matrix pics x nodes of squared distances.
dist2_matrix <- function(X, W) {
  x2 <- rowSums(X * X)          # pics
  w2 <- rowSums(W * W)          # nodes
  d2 <- outer(x2, w2, "+") - 2 * (X %*% t(W))
  # Guard tiny negative due to rounding (only for identical vectors)
  d2[d2 < 0] <- 0
  d2
}

# Winner indices (1-based in R) per picture: smallest distance, tie -> smaller node number.
# which.min returns first occurrence, which is the smaller node number.
winners <- function(X, W) {
  d2 <- dist2_matrix(X, W)
  vapply(seq_len(nrow(d2)), function(i) which.min(d2[i, ]), integer(1))
}

# One stage: train W (nodes x feat) on grid n x n, R rounds, widths a->b.
train_stage <- function(W, n, R, a, b) {
  N <- n * n
  # Grid coordinates of nodes (0-based), node index = n*row+col
  rows_node <- rep(0:(n - 1), times = n)   # row repeats? Need check order:
  # Node order: row 0: cols 0..n-1, row 1: ..., so row = rep(0:(n-1), each=n)
  rows_node <- rep(0:(n - 1), each = n)
  cols_node <- rep(0:(n - 1), times = n)
  for (t in 0:(R - 1)) {
    s <- a + (b - a) * t / (R - 1)
    win <- winners(X, W)  # 1-based
    # Grid coords of winners (0-based)
    win_rows <- (win - 1) %/% n
    win_cols <- (win - 1) %% n
    # d2 between every node (rows) and every picture's winner (cols)
    # matrix nodes x pics
    dr <- outer(rows_node, win_rows, "-")^2  # careful: outer with ^? compute separately
    # Actually outer returns matrix; square it:
    dr2 <- outer(rows_node, win_rows, function(aa, bb) (aa - bb)^2)
    dc2 <- outer(cols_node, win_cols, function(aa, bb) (aa - bb)^2)
    d2_grid <- dr2 + dc2
    weights <- exp(-d2_grid / (2 * s^2))  # nodes x pics
    denom <- rowSums(weights)
    numer <- weights %*% X  # nodes x feat
    W <- numer / denom[row(numer)]  # divide each row by its own denominator
  }
  W
}

# Initial map: node i (0-based) gets picture floor(i * 600 / N)
init_map <- function(n) {
  N <- n * n
  idx <- floor(seq_len(N) - 1) # placeholder
  # 0-based i = 0..N-1
  pic_idx <- floor((0:(N - 1)) * n_pic / N) + 1  # to 1-based
  X[pic_idx, , drop = FALSE]
}

grow_map <- function(W_old, n_old, n_new) {
  # new node row r, col c (0-based) <- old node floor(r/2), floor(c/2)
  # Assume n_new = 2*n_old
  stopifnot(n_new == 2 * n_old)
  W_new <- matrix(NA_real_, nrow = n_new * n_new, ncol = n_feat)
  for (r in 0:(n_new - 1)) {
    for (c in 0:(n_new - 1)) {
      old_idx <- n_old * floor(r / 2) + floor(c / 2) + 1  # 1-based
      W_new[n_new * r + c + 1, ] <- W_old[old_idx, ]
    }
  }
  W_new
}

evaluate <- function(W, n) {
  d2 <- dist2_matrix(X, W)
  win <- vapply(seq_len(nrow(d2)), function(i) which.min(d2[i, ]), integer(1))
  dists <- sqrt(d2[cbind(seq_len(n_pic), win)])
  list(error = mean(dists), empty = length(setdiff(seq_len(n * n), unique(win))))
}

# Normal
W_normal <- train_stage(init_map(16), 16, 40, 8, 0.5)
ev_normal <- evaluate(W_normal, 16)

# Growing
W_g <- train_stage(init_map(4), 4, 10, 2, 0.5)
W_g <- train_stage(grow_map(W_g, 4, 8), 8, 10, 2, 0.5)
W_g <- train_stage(grow_map(W_g, 8, 16), 16, 10, 2, 0.5)
ev_growing <- evaluate(W_g, 16)

# Rival
W_rival <- train_stage(init_map(16), 16, 13, 8, 0.5)
ev_rival <- evaluate(W_rival, 16)

work_normal <- 40 * 600 * 256
work_growing <- 10 * 600 * 16 + 10 * 600 * 64 + 10 * 600 * 256
work_rival <- 13 * 600 * 256

fmt <- function(x) sprintf("%.17g", x)
json <- sprintf('{"work_normal": %s, "work_growing": %s, "work_rival": %s, "error_normal": %s, "error_growing": %s, "error_rival": %s, "empty_normal": %s, "empty_growing": %s, "empty_rival": %s}',
  work_normal, work_growing, work_rival,
  fmt(ev_normal$error), fmt(ev_growing$error), fmt(ev_rival$error),
  ev_normal$empty, ev_growing$empty, ev_rival$empty)
cat(json, "\n")
writeLines(json, "results.json")
