# Self-organizing map: 8 x 5 grid, 10000 steps, double precision.
# Only base R is used.

# ---- Load inputs ----
iris <- read.csv("iris.csv", stringsAsFactors = FALSE)
# Columns 1-4 are the measurements, column 5 is Species.
Xraw <- as.matrix(iris[, 1:4])          # 150 x 4, row = flower, col = measurement
rownames(Xraw) <- NULL
colnames(Xraw) <- NULL
species <- iris[, 5]

start <- as.integer(read.csv("start.csv", stringsAsFactors = FALSE)$flower)  # length 40
ord <- as.integer(read.csv("order.csv", stringsAsFactors = FALSE)$flower)    # length 10000

# ---- 1. Z-score (divide by n = 150, not n-1) ----
n <- nrow(Xraw)   # 150
means <- colMeans(Xraw)
# population SD: sqrt(mean((x-mean)^2))
sds <- sqrt(colMeans((Xraw - rep(means, each = n))^2))
# The above rep() is column-wise in R; verify explicitly with a loop-free
# check below and also recompute per column to be unambiguous:
sds <- sapply(1:4, function(j) sqrt(mean((Xraw[, j] - means[j])^2)))
Z <- matrix(0, nrow = n, ncol = 4)
for (j in 1:4) {
  Z[, j] <- (Xraw[, j] - means[j]) / sds[j]
}

# Small 3x4 pattern test of R matrix order (rows vs columns):
# matrix() fills column-by-column by default; byrow=TRUE fills row-by-row.
# We therefore always assign by explicit row/column indices below,
# and check that a byrow matrix has the intended row-major layout.
pat <- matrix(1:12, nrow = 3, ncol = 4, byrow = TRUE)
stopifnot(all(pat[1, ] == c(1, 2, 3, 4)), all(pat[2, ] == c(5, 6, 7, 8)),
          all(pat[3, ] == c(9, 10, 11, 12)))
# Also confirm column-wise default: matrix(1:12, nrow=3, ncol=4)[1,] == 1,4,7,10
stopifnot(all(matrix(1:12, nrow = 3, ncol = 4)[1, ] == c(1, 4, 7, 10)))

# ---- Grid geometry ----
n_rows <- 8
n_cols <- 5
K <- 40
node_row <- integer(K)
node_col <- integer(K)
for (k in 0:39) {
  node_row[k + 1] <- k %/% n_cols   # row 0..7
  node_col[k + 1] <- k %%  n_cols   # col 0..4
}

# Initial weights: node k (0-based) <- z-scored flower start[k+1] (1-based row)
init_weights <- matrix(0, nrow = K, ncol = 4)
for (k in 0:39) {
  f <- start[k + 1] + 1   # flower number -> 1-based row in Z
  for (j in 1:4) init_weights[k + 1, j] <- Z[f, j]
}

# ---- Simple version: plain loops ----
train_simple <- function(W) {
  for (t in 0:9999) {
    x <- Z[ord[t + 1] + 1, ]   # one flower, 4 values
    # Best node: smallest squared Euclidean distance, lowest number on tie.
    best <- 1L
    best_d2 <- Inf
    for (k in 1:K) {
      d2 <- 0
      for (j in 1:4) d2 <- d2 + (x[j] - W[k, j])^2
      if (d2 < best_d2) { best_d2 <- d2; best <- k }
    }
    alpha <- 0.5 * (0.01 / 0.5)^(t / 9999)
    sigma <- 3 * (0.5 / 3)^(t / 9999)
    for (k in 1:K) {
      d2g <- (node_row[k] - node_row[best])^2 + (node_col[k] - node_col[best])^2
      coef <- alpha * exp(-d2g / (2 * sigma^2))
      for (j in 1:4) {
        W[k, j] <- W[k, j] + coef * (x[j] - W[k, j])
      }
    }
  }
  W
}

# ---- Fast version: vectorised ----
train_fast <- function(W) {
  # Precompute grid distance squared between every pair of nodes (40 x 40).
  # d2mat[k, b] = squared grid distance between node k and node b.
  dr <- outer(node_row, node_row, "-")   # dr[k,b] = row[k] - row[b]
  dc <- outer(node_col, node_col, "-")
  d2mat <- dr^2 + dc^2
  for (t in 0:9999) {
    x <- Z[ord[t + 1] + 1, ]   # length-4 vector
    # Squared Euclidean distances to all nodes (vectorised).
    # diff[k,j] = x[j] - W[k,j]; R recycles x down columns correctly
    # because W is stored column-by-column: each column gets its own x[j].
    diff <- matrix(x, nrow = K, ncol = 4, byrow = TRUE) - W
    # Safer explicit construction to avoid any recycling ambiguity:
    # (already done above via byrow matrix; verify shape)
    dist2 <- rowSums(diff^2)
    best <- which.min(dist2)   # first minimum = lowest node number on tie
    alpha <- 0.5 * (0.01 / 0.5)^(t / 9999)
    sigma <- 3 * (0.5 / 3)^(t / 9999)
    coef <- alpha * exp(-d2mat[, best] / (2 * sigma^2))  # length 40
    W <- W + coef * diff   # coef recycled down each column: coef[k] * diff[k,j]
  }
  W
}

W_simple <- train_simple(init_weights)
W_fast <- train_fast(init_weights)

max_diff <- max(abs(W_simple - W_fast))
# Use the fast (vectorised) result as the final weights; the two versions
# should agree to numerical precision.
W <- W_fast

# ---- 5. Metrics with final weights ----
# Best and second-best node for every flower.
best_node <- integer(n)
second_node <- integer(n)
dist_best <- numeric(n)
for (f in 1:n) {
  d2 <- rowSums((matrix(Z[f, ], nrow = K, ncol = 4, byrow = TRUE) - W)^2)
  # Order nodes by distance; ties broken by node number (stable order).
  o <- order(d2, seq_len(K))
  best_node[f] <- o[1]
  second_node[f] <- o[2]
  dist_best[f] <- sqrt(d2[o[1]])
}
qe <- mean(dist_best)

# Topologically neighbours: |row diff| <= 1 and |col diff| <= 1
te <- 0
for (f in 1:n) {
  dr <- abs(node_row[best_node[f]] - node_row[second_node[f]])
  dc <- abs(node_col[best_node[f]] - node_col[second_node[f]])
  if (!(dr <= 1 && dc <= 1)) te <- te + 1
}
te <- te / n

nodes_used <- length(unique(best_node))

# Purity: for each node, share of its flowers belonging to its most frequent species.
purity_num <- 0
for (k in 1:K) {
  idx <- which(best_node == k)
  if (length(idx) > 0) {
    tab <- table(species[idx])
    purity_num <- purity_num + max(tab)
  }
}
purity <- purity_num / n

# ---- Write outputs ----
# weights.csv: node,row,col,w1,w2,w3,w4 ; node 0..39, >=12 significant digits
lines <- c("node,row,col,w1,w2,w3,w4")
for (k in 0:39) {
  lines <- c(lines, sprintf("%d,%d,%d,%s,%s,%s,%s",
                            k, node_row[k + 1], node_col[k + 1],
                            format(W[k + 1, 1], digits = 15, scientific = FALSE),
                            format(W[k + 1, 2], digits = 15, scientific = FALSE),
                            format(W[k + 1, 3], digits = 15, scientific = FALSE),
                            format(W[k + 1, 4], digits = 15, scientific = FALSE)))
}
writeLines(lines, "weights.csv")

# nodes.csv: flower,node ; flower 0..149
lines2 <- c("flower,node")
for (f in 0:149) lines2 <- c(lines2, sprintf("%d,%d", f, best_node[f + 1] - 1))
writeLines(lines2, "nodes.csv")

# results.json
json <- sprintf('{"qe": %.12g, "te": %.12g, "nodes_used": %d, "purity": %.12g, "max_diff": %.12g}',
                qe, te, nodes_used, purity, max_diff)
writeLines(json, "results.json")

cat(sprintf("qe=%.12g te=%.12g nodes_used=%d purity=%.12g max_diff=%.12g\n",
            qe, te, nodes_used, purity, max_diff))
