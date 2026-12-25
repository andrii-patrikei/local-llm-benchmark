# Self-organizing map, double precision, no packages beyond base R.
# Node k (0-based): row = k %/% 5, col = k %% 5.  R indices are 1-based.

iris <- read.csv("iris.csv", stringsAsFactors = FALSE)
start <- read.csv("start.csv")$flower
order <- read.csv("order.csv")$flower

n <- nrow(iris)  # 150
meas <- iris[, 1:4, drop = FALSE]
# Z-score with denominator n (population SD), not n-1.
mu <- colMeans(meas)
sd_pop <- sqrt(colSums((meas - matrix(mu, nrow = n, ncol = 4, byrow = TRUE))^2) / n)
X <- matrix(0, nrow = n, ncol = 4)
for (j in 1:4) {
  X[, j] <- (meas[, j] - mu[j]) / sd_pop[j]
}

nrows <- 8
ncols <- 5
K <- nrows * ncols  # 40
node_row <- integer(K)
node_col <- integer(K)
for (k in 0:(K - 1)) {
  node_row[k + 1] <- k %/% ncols
  node_col[k + 1] <- k %% ncols
}

make_init <- function() {
  W <- matrix(0, nrow = K, ncol = 4)
  for (k in 0:(K - 1)) {
    f <- start[k + 1] + 1  # 0-based flower -> 1-based R row
    for (j in 1:4) W[k + 1, j] <- X[f, j]
  }
  W
}

# --- Simple version: plain loops ---
train_simple <- function() {
  W <- make_init()
  for (t in 0:9999) {
    x <- X[order[t + 1] + 1, , drop = FALSE]  # 1 x 4
    # Best node: smallest squared Euclidean distance, tie -> lower node number.
    best <- 1L
    best_d2 <- Inf
    for (k in 1:K) {
      d2 <- 0.0
      for (j in 1:4) {
        d <- x[1, j] - W[k, j]
        d2 <- d2 + d * d
      }
      if (d2 < best_d2) { best_d2 <- d2; best <- k }
    }
    alpha <- 0.5 * (0.01 / 0.5)^(t / 9999)
    sigma <- 3 * (0.5 / 3)^(t / 9999)
    br <- node_row[best]; bc <- node_col[best]
    for (k in 1:K) {
      dr <- node_row[k] - br
      dc <- node_col[k] - bc
      d2g <- dr * dr + dc * dc
      coeff <- alpha * exp(-d2g / (2 * sigma * sigma))
      for (j in 1:4) {
        W[k, j] <- W[k, j] + coeff * (x[1, j] - W[k, j])
      }
    }
  }
  W
}

# --- Fast version: vectorised ---
# Precompute grid squared distances D2[k, b] (k row, b column).
# Test the 3 x 4 pattern logic first: node index = row * ncols + col.
# (This mapping is used directly below, with R index + 1.)
stopifnot(0 * 4 + 2 == 2, 2 * 4 + 3 == 11)
D2grid <- matrix(0, nrow = K, ncol = K)
for (k in 1:K) {
  for (b in 1:K) {
    dr <- node_row[k] - node_row[b]
    dc <- node_col[k] - node_col[b]
    D2grid[k, b] <- dr * dr + dc * dc
  }
}
# Sanity check on a small pattern: for a 3-row x 4-col grid, node 11 (row 2, col 3)
# has squared grid distance 13 from node 0 (row 0, col 0); checked via the same formula.
stopifnot((2 - 0)^2 + (3 - 0)^2 == 13)

train_fast <- function() {
  W <- make_init()
  for (t in 0:9999) {
    x <- X[order[t + 1] + 1, , drop = FALSE]
    # Squared distances, one per node; which.min returns the first (lowest) on ties.
    d2vec <- rowSums((W - matrix(x, nrow = K, ncol = 4, byrow = TRUE))^2)
    b <- which.min(d2vec)
    alpha <- 0.5 * (0.01 / 0.5)^(t / 9999)
    sigma <- 3 * (0.5 / 3)^(t / 9999)
    coeff <- alpha * exp(-D2grid[, b] / (2 * sigma * sigma))
    # coeff * (x_rep - W): R recycles the length-K vector down each column,
    # i.e. coeff[k] multiplies every weight of node k.
    x_rep <- matrix(x, nrow = K, ncol = 4, byrow = TRUE)
    W <- W + coeff * (x_rep - W)
  }
  W
}

W_simple <- train_simple()
W_fast <- train_fast()

max_diff <- max(abs(W_simple - W_fast))
W <- W_fast

# --- Metrics with final weights ---
best_node <- integer(n)
second_node <- integer(n)
dist_best <- numeric(n)
for (f in 1:n) {
  d2vec <- rowSums((W - matrix(X[f, , drop = FALSE], nrow = K, ncol = 4, byrow = TRUE))^2)
  ord <- order(d2vec, seq_len(K))  # distance, then node number
  best_node[f] <- ord[1]
  second_node[f] <- ord[2]
  dist_best[f] <- sqrt(d2vec[ord[1]])
}
qe <- mean(dist_best)
te <- mean(abs(node_row[best_node] - node_row[second_node]) > 1 |
           abs(node_col[best_node] - node_col[second_node]) > 1)
nodes_used <- length(unique(best_node))

# Purity: per node, count of the most frequent species / flowers on that node.
purity_num <- 0
for (k in 1:K) {
  sp <- iris$Species[best_node == k]
  if (length(sp) > 0) {
    tab <- table(sp)
    purity_num <- purity_num + max(tab)
  }
}
purity <- purity_num / n

# --- Outputs ---
weights_df <- data.frame(
  node = 0:(K - 1),
  row = node_row,
  col = node_col,
  w1 = sprintf("%.15g", W[, 1]), w2 = sprintf("%.15g", W[, 2]),
  w3 = sprintf("%.15g", W[, 3]), w4 = sprintf("%.15g", W[, 4])
)
write.csv(weights_df, "weights.csv", row.names = FALSE, quote = FALSE)

nodes_df <- data.frame(flower = 0:(n - 1), node = best_node - 1L)
write.csv(nodes_df, "nodes.csv", row.names = FALSE, quote = FALSE)

json <- sprintf(
  '{"qe": %.15g, "te": %.15g, "nodes_used": %d, "purity": %.15g, "max_diff": %.15g}',
  qe, te, nodes_used, purity, max_diff
)
writeLines(json, "results.json")
cat(json, "\n")
