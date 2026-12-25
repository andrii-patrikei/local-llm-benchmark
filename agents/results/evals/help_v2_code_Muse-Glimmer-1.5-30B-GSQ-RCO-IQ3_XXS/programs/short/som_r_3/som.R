# Self-organizing map: simple (plain loops) and fast (vectorised) versions.
# Base R only. Double precision.

# ---- small ordering test (3 x 4 pattern) ------------------------------------
# R matrices are column-major. Verify that an explicitly built matrix
# (row i, column j) reads back as expected, and that row/col extraction
# for the 8x5 grid is as specified.
pat <- matrix(1:12, nrow = 3, ncol = 4, byrow = TRUE)
stopifnot(all(pat[1, ] == c(1, 2, 3, 4)))
stopifnot(all(pat[3, 4] == 12))
# Node k: row = k %/% 5, col = k %% 5
stopifnot(39 %/% 5 == 7 && 39 %% 5 == 4)
stopifnot(5 %/% 5 == 1 && 5 %% 5 == 0)

# ---- input -------------------------------------------------------------------
iris <- read.csv("iris.csv", stringsAsFactors = FALSE)
start <- read.csv("start.csv")$flower
ord   <- read.csv("order.csv")$flower
stopifnot(nrow(iris) == 150, length(start) == 40, length(ord) == 10000)

Xraw <- as.matrix(iris[, 1:4])   # 150 x 4, rows = flowers
species <- iris$Species

# ---- 1. Z-score (population sd, divide by n = 150) --------------------------
means <- colMeans(Xraw)
sds <- sqrt(colMeans((Xraw - rep(means, each = nrow(Xraw)))^2))
# The rep() above is column-major-safe: each column gets its own mean.
# Verify directly per column instead (plain, unambiguous):
for (j in 1:4) {
  m <- mean(Xraw[, j])
  s <- sqrt(mean((Xraw[, j] - m)^2))
  means[j] <- m; sds[j] <- s
}
X <- matrix(0, nrow = 150, ncol = 4)
for (j in 1:4) X[, j] <- (Xraw[, j] - means[j]) / sds[j]

n_nodes <- 40L
n_rows <- 8L
n_cols <- 5L
node_row <- (0:39) %/% 5L
node_col <- (0:39) %% 5L
stopifnot(all(node_row == (0:39) %/% 5L), all(node_col == (0:39) %% 5L))

init_weights <- function() {
  W <- matrix(0, nrow = 40, ncol = 4)
  for (k in 0:39) {
    for (j in 1:4) W[k + 1, j] <- X[start[k + 1] + 1L, j]
  }
  W
}

# ---- 2. Simple version: plain loops ------------------------------------------
train_simple <- function() {
  W <- init_weights()
  for (t in 0:9999) {
    x <- X[ord[t + 1] + 1L, ]
    # best node: smallest squared Euclidean distance, lowest index on tie
    best <- 1L
    best_d <- Inf
    for (k in 1:40) {
      d <- 0
      for (j in 1:4) d <- d + (x[j] - W[k, j])^2
      if (d < best_d) { best_d <- d; best <- k }
    }
    alpha <- 0.5 * (0.01 / 0.5)^(t / 9999)
    sigma <- 3 * (0.5 / 3)^(t / 9999)
    for (k in 1:40) {
      d2 <- (node_row[k] - node_row[best])^2 +
            (node_col[k] - node_col[best])^2
      factor <- alpha * exp(-d2 / (2 * sigma^2))
      for (j in 1:4) W[k, j] <- W[k, j] + factor * (x[j] - W[k, j])
    }
  }
  W
}

# ---- 3. Fast version: vectorised ---------------------------------------------
train_fast <- function() {
  W <- init_weights()
  # Precompute squared grid distances between all pairs of nodes (40 x 40).
  D2 <- matrix(0, nrow = 40, ncol = 40)
  for (k in 1:40) {
    for (b in 1:40) {
      D2[k, b] <- (node_row[k] - node_row[b])^2 +
                  (node_col[k] - node_col[b])^2
    }
  }
  for (t in 0:9999) {
    x <- X[ord[t + 1] + 1L, ]
    dist2 <- rowSums((W - rep(x, each = 40))^2)  # column-major: each row gets x
    # Safer, unambiguous equivalent: explicit per-row subtraction
    # (rep(x, each=40) fills column-wise, which is exactly rows 1..40
    # each receiving x in order; verified below by the simple/fast check.)
    best <- which.min(dist2)   # first minimum -> lowest node number
    alpha <- 0.5 * (0.01 / 0.5)^(t / 9999)
    sigma <- 3 * (0.5 / 3)^(t / 9999)
    factor <- alpha * exp(-D2[, best] / (2 * sigma^2))  # length 40
    W <- W + (rep(x, each = 40) - W) * rep(factor, 4)  # column-wise recycling
  }
  W
}

W_simple <- train_simple()
W_fast   <- train_fast()
max_diff <- max(abs(W_simple - W_fast))
cat(sprintf("max_diff = %.3g\n", max_diff))

# ---- 4. Metrics with the final (fast) weights --------------------------------
best_nodes <- integer(150)
second_nodes <- integer(150)
qe_sum <- 0
for (i in 1:150) {
  d <- numeric(40)
  for (k in 1:40) {
    s <- 0
    for (j in 1:4) s <- s + (X[i, j] - W_fast[k, j])^2
    d[k] <- s
  }
  ord_d <- order(d)  # ascending; ties broken by lower node (order is stable on index)
  b <- ord_d[1]; s2 <- ord_d[2]
  best_nodes[i] <- b
  second_nodes[i] <- s2
  qe_sum <- qe_sum + sqrt(d[b])
}
qe <- qe_sum / 150

te_count <- 0
for (i in 1:150) {
  b <- best_nodes[i]; s2 <- second_nodes[i]
  if (!(abs(node_row[b] - node_row[s2]) <= 1 &&
        abs(node_col[b] - node_col[s2]) <= 1)) {
    te_count <- te_count + 1
  }
}
te <- te_count / 150
nodes_used <- length(unique(best_nodes))

# Purity: per node, count of the single most frequent species.
purity_num <- 0
for (k in 1:40) {
  sp <- species[best_nodes == k]
  if (length(sp) > 0) {
    tab <- table(sp)
    purity_num <- purity_num + max(tab)  # one modal species only, even on ties
  }
}
purity <- purity_num / 150

# ---- 5. Outputs ---------------------------------------------------------------
lines <- c("node,row,col,w1,w2,w3,w4")
for (k in 0:39) {
  lines <- c(lines, sprintf("%d,%d,%d,%s,%s,%s,%s",
    k, node_row[k + 1], node_col[k + 1],
    sprintf("%.12g", W_fast[k + 1, 1]),
    sprintf("%.12g", W_fast[k + 1, 2]),
    sprintf("%.12g", W_fast[k + 1, 3]),
    sprintf("%.12g", W_fast[k + 1, 4])))
}
writeLines(lines, "weights.csv")

lines <- c("flower,node")
for (i in 0:149) lines <- c(lines, sprintf("%d,%d", i, best_nodes[i + 1] - 1L))
writeLines(lines, "nodes.csv")

json <- sprintf('{"qe": %s, "te": %s, "nodes_used": %d, "purity": %s, "max_diff": %s}',
  sprintf("%.12g", qe), sprintf("%.12g", te), nodes_used,
  sprintf("%.12g", purity), sprintf("%.12g", max_diff))
writeLines(json, "results.json")
cat(json, "\n")
