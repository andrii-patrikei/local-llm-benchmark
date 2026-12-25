# Self-organizing map (SOM), double precision, base R only.
# Small order test first: a 3 x 4 matrix in R fills column by column,
# so check the grid mapping explicitly before using it.
# Node k: row = k %/% 5, col = k %% 5.  Grid arrays are indexed
# [row+1, col+1]; a plain 40 x 4 weight matrix is indexed by node+1.
test_mat <- matrix(1:12, nrow = 3, ncol = 4)  # column-major fill
stopifnot(test_mat[1, 1] == 1, test_mat[2, 1] == 2, test_mat[3, 1] == 3,
          test_mat[1, 2] == 4, test_mat[1, 4] == 10)
# Node mapping check on a 3x4 analogue (rows 0..2, cols 0..3):
for (kk in 0:11) {
  stopifnot((kk %/% 4) >= 0 && (kk %/% 4) <= 2 && (kk %% 4) >= 0 && (kk %% 4) <= 3)
}

iris <- read.csv("iris.csv", check.names = FALSE)
start_df <- read.csv("start.csv")
order_df <- read.csv("order.csv")
start <- as.integer(start_df$flower)      # 40 values, 0-based
ord <- as.integer(order_df$flower)       # 10000 values, 0-based

# 1. Z-score each of the 4 measurements (population sd, divide by n).
Xraw <- as.matrix(iris[, c("Sepal.Length", "Sepal.Width", "Petal.Length", "Petal.Width")])
storage.mode(Xraw) <- "double"
n <- nrow(Xraw)  # 150
means <- colMeans(Xraw)
sds <- sqrt(colMeans((Xraw - rep(means, each = n))^2))  # divide by n
# rep(means, each=n) recycles column by column correctly for a matrix:
# element (i,j) gets means[j] because column-major order.
Z <- (Xraw - rep(means, each = n)) / rep(sds, each = n)
storage.mode(Z) <- "double"

# Map geometry: 8 rows x 5 columns, 40 nodes.
n_rows <- 8L; n_cols <- 5L; n_nodes <- 40L
node_row <- integer(n_nodes); node_col <- integer(n_nodes)
for (k in 0:(n_nodes - 1)) {
  node_row[k + 1] <- k %/% n_cols
  node_col[k + 1] <- k %% n_cols
}

init_weights <- function() {
  W <- matrix(0.0, nrow = n_nodes, ncol = 4)
  for (k in 0:(n_nodes - 1)) {
    for (d in 1:4) W[k + 1, d] <- Z[start[k + 1] + 1, d]
  }
  W
}

# ---- Simple version: plain loops ----
W_simple <- init_weights()
for (t in 0:9999) {
  x <- Z[ord[t + 1] + 1, ]
  # Best node: smallest squared Euclidean distance, ties -> lower number.
  best <- 0L; best_d2 <- Inf
  for (k in 0:(n_nodes - 1)) {
    d2 <- 0.0
    for (d in 1:4) d2 <- d2 + (x[d] - W_simple[k + 1, d])^2
    if (d2 < best_d2) { best_d2 <- d2; best <- k }
  }
  frac <- t / 9999
  alpha <- 0.5 * (0.01 / 0.5)^frac
  sigma <- 3 * (0.5 / 3)^frac
  for (k in 0:(n_nodes - 1)) {
    dr <- node_row[k + 1] - node_row[best + 1]
    dc <- node_col[k + 1] - node_col[best + 1]
    d2 <- dr * dr + dc * dc
    fac <- alpha * exp(-d2 / (2 * sigma * sigma))
    for (d in 1:4) W_simple[k + 1, d] <- W_simple[k + 1, d] + fac * (x[d] - W_simple[k + 1, d])
  }
}

# ---- Fast version: vectorized ----
# Precompute grid squared distances D2[k, b] for all node pairs.
D2 <- matrix(0.0, nrow = n_nodes, ncol = n_nodes)
for (k in 0:(n_nodes - 1)) {
  for (b in 0:(n_nodes - 1)) {
    dr <- node_row[k + 1] - node_row[b + 1]
    dc <- node_col[k + 1] - node_col[b + 1]
    D2[k + 1, b + 1] <- dr * dr + dc * dc
  }
}
W_fast <- init_weights()
for (t in 0:9999) {
  x <- Z[ord[t + 1] + 1, ]
  # Squared distances, vectorized (column-major recycling handled explicitly
  # via outer / matrix construction, not by relying on ambiguous recycling).
  diff <- matrix(0.0, nrow = n_nodes, ncol = 4)
  for (d in 1:4) diff[, d] <- x[d] - W_fast[, d]
  dist2 <- rowSums(diff * diff)
  best <- which.min(dist2) - 1  # first minimum = lowest node number
  frac <- t / 9999
  alpha <- 0.5 * (0.01 / 0.5)^frac
  sigma <- 3 * (0.5 / 3)^frac
  fac <- alpha * exp(-D2[, best + 1] / (2 * sigma * sigma))  # length 40
  W_fast <- W_fast + outer(fac, rep(1.0, 4)) * diff
}

max_diff <- max(abs(W_simple - W_fast))
W <- W_fast

# ---- Metrics with final weights ----
best_node <- integer(n)
qe_sum <- 0.0; te_count <- 0L
for (i in 1:n) {
  d2vec <- numeric(n_nodes)
  for (k in 0:(n_nodes - 1)) {
    d2 <- 0.0
    for (d in 1:4) d2 <- d2 + (Z[i, d] - W[k + 1, d])^2
    d2vec[k + 1] <- d2
  }
  ord_nodes <- order(d2vec)  # stable increasing; ties keep lower node first
  b1 <- ord_nodes[1] - 1; b2 <- ord_nodes[2] - 1
  best_node[i] <- b1
  qe_sum <- qe_sum + sqrt(d2vec[b1 + 1])
  if (!(abs(node_row[b1 + 1] - node_row[b2 + 1]) <= 1 &&
        abs(node_col[b1 + 1] - node_col[b2 + 1]) <= 1)) {
    te_count <- te_count + 1L
  }
}
qe <- qe_sum / n
te <- te_count / n
nodes_used <- length(unique(best_node))

# Purity: per node, count of most frequent species (ties: one species only).
species <- as.character(iris$Species)
purity_num <- 0L
for (k in 0:(n_nodes - 1)) {
  assigned <- species[best_node == k]
  if (length(assigned) > 0) {
    tab <- table(assigned)
    purity_num <- purity_num + max(tab)
  }
}
purity <- purity_num / n

# ---- Write outputs ----
# weights.csv: node,row,col,w1,w2,w3,w4 with >=12 significant digits.
lines <- character(n_nodes + 1)
lines[1] <- "node,row,col,w1,w2,w3,w4"
for (k in 0:(n_nodes - 1)) {
  lines[k + 2] <- sprintf("%d,%d,%d,%.15g,%.15g,%.15g,%.15g",
                          k, node_row[k + 1], node_col[k + 1],
                          W[k + 1, 1], W[k + 1, 2], W[k + 1, 3], W[k + 1, 4])
}
writeLines(lines, "weights.csv")

lines2 <- character(n + 1)
lines2[1] <- "flower,node"
for (i in 1:n) lines2[i + 1] <- sprintf("%d,%d", i - 1L, best_node[i])
writeLines(lines2, "nodes.csv")

json <- sprintf('{"qe": %.15g, "te": %.15g, "nodes_used": %d, "purity": %.15g, "max_diff": %.15g}',
                qe, te, nodes_used, purity, max_diff)
writeLines(json, "results.json")
cat(sprintf("qe=%.6f te=%.6f nodes_used=%d purity=%.6f max_diff=%.3e\n",
            qe, te, nodes_used, purity, max_diff))
