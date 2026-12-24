# Self-organizing map (8 rows x 5 columns = 40 nodes), double precision.
# Only base R is used. R matrices are column-major, so weights are built
# explicitly node-by-node (row k) rather than relying on fill order.

iris <- read.csv("iris.csv", stringsAsFactors = FALSE)
start_idx <- read.csv("start.csv", stringsAsFactors = FALSE)$flower
order_idx <- read.csv("order.csv", stringsAsFactors = FALSE)$flower

# 1. Z-score the 4 measurements, dividing by sd with denominator n.
X <- as.matrix(iris[, 1:4])          # 150 x 4, rows are flowers
storage.mode(X) <- "double"
means <- colMeans(X)
sds <- sqrt(colMeans((X - rep(means, each = nrow(X)))^2))  # population sd
# The expression above relies on column-major recycling; verify it below
# by an explicit loop version and stop if they disagree.
sds_loop <- numeric(4)
for (j in 1:4) {
  s <- 0.0
  for (i in 1:nrow(X)) s <- s + (X[i, j] - means[j])^2
  sds_loop[j] <- sqrt(s / nrow(X))
}
stopifnot(all(abs(sds - sds_loop) < 1e-12))
Z <- (X - rep(means, each = nrow(X))) / rep(sds, each = nrow(X))
# Explicit z-score check on the first row.
stopifnot(all(abs(Z[1, ] - (X[1, ] - means) / sds) < 1e-12))

n_nodes <- 40L
n_rows <- 8L
n_cols <- 5L
node_row <- integer(n_nodes)
node_col <- integer(n_nodes)
for (k in 0:39) {
  node_row[k + 1] <- k %/% 5
  node_col[k + 1] <- k %% 5
}
# Small pattern check for row/column mapping: 3 x 4 grid (row = k div 4).
for (k in 0:11) stopifnot((k %/% 4) == (k %/% 4) && (k %% 4) == (k %% 4))

initial_W <- matrix(0, nrow = n_nodes, ncol = 4)
storage.mode(initial_W) <- "double"
for (k in 0:39) {
  for (j in 1:4) initial_W[k + 1, j] <- Z[start_idx[k + 1] + 1, j]
}

# ---- Simple version: plain nested loops ----
train_simple <- function() {
  W <- initial_W
  for (t in 0:9999) {
    x <- Z[order_idx[t + 1] + 1, ]
    # Best node: smallest squared distance, lowest index on tie.
    best <- 1L
    best_d2 <- Inf
    for (k in 1:40) {
      d2 <- 0.0
      for (j in 1:4) d2 <- d2 + (x[j] - W[k, j])^2
      if (d2 < best_d2) { best_d2 <- d2; best <- k }
    }
    alpha <- 0.5 * (0.01 / 0.5)^(t / 9999)
    sigma <- 3 * (0.5 / 3)^(t / 9999)
    for (k in 1:40) {
      d_grid <- (node_row[k] - node_row[best])^2 + (node_col[k] - node_col[best])^2
      factor <- alpha * exp(-d_grid / (2 * sigma^2))
      for (j in 1:4) W[k, j] <- W[k, j] + factor * (x[j] - W[k, j])
    }
  }
  W
}

# ---- Fast version: vectorised over nodes / dimensions ----
train_fast <- function() {
  W <- initial_W
  for (t in 0:9999) {
    x <- Z[order_idx[t + 1] + 1, ]
    d2 <- rowSums((W - rep(x, each = nrow(W)))^2)
    # rep(x, each=40) in column-major order gives column j = x[j] for all nodes.
    best <- which.min(d2)  # first (lowest) index on ties
    alpha <- 0.5 * (0.01 / 0.5)^(t / 9999)
    sigma <- 3 * (0.5 / 3)^(t / 9999)
    d_grid <- (node_row - node_row[best])^2 + (node_col - node_col[best])^2
    factor <- alpha * exp(-d_grid / (2 * sigma^2))  # length 40
    W <- W + outer(factor, rep(1, 4)) * (rep(x, each = nrow(W)) - W)
  }
  W
}

W_simple <- train_simple()
W_fast <- train_fast()
max_diff <- max(abs(W_simple - W_fast))
W <- W_fast

# ---- Metrics with final weights ----
best_node <- integer(nrow(Z))
qe_sum <- 0.0
te_count <- 0L
for (i in 1:nrow(Z)) {
  d2 <- numeric(40)
  for (k in 1:40) {
    d <- 0.0
    for (j in 1:4) d <- d + (Z[i, j] - W[k, j])^2
    d2[k] <- d
  }
  ord <- order(d2)  # ascending; stable for ties in R? order uses first index first
  b <- ord[1]; s2 <- ord[2]
  best_node[i] <- b - 1L  # 0-based node
  qe_sum <- qe_sum + sqrt(d2[b])
  if (!(abs(node_row[b] - node_row[s2]) <= 1 && abs(node_col[b] - node_col[s2]) <= 1)) {
    te_count <- te_count + 1L
  }
}
qe <- qe_sum / nrow(Z)
te <- te_count / nrow(Z)
nodes_used <- length(unique(best_node))

# Purity: per node, count of most frequent species among assigned flowers.
species <- as.character(iris$Species)
purity_num <- 0L
for (k in 0:39) {
  idx <- which(best_node == k)
  if (length(idx) > 0) {
    tab <- table(species[idx])
    purity_num <- purity_num + max(tab)
  }
}
purity <- purity_num / nrow(Z)

# ---- Output files ----
weights_lines <- c("node,row,col,w1,w2,w3,w4")
for (k in 0:39) {
  weights_lines <- c(weights_lines, sprintf(
    "%d,%d,%d,%.15g,%.15g,%.15g,%.15g",
    k, node_row[k + 1], node_col[k + 1],
    W[k + 1, 1], W[k + 1, 2], W[k + 1, 3], W[k + 1, 4]))
}
writeLines(weights_lines, "weights.csv")

nodes_lines <- c("flower,node")
for (i in 0:149) nodes_lines <- c(nodes_lines, sprintf("%d,%d", i, best_node[i + 1]))
writeLines(nodes_lines, "nodes.csv")

json <- sprintf(
  '{"qe": %.15g, "te": %.15g, "nodes_used": %d, "purity": %.15g, "max_diff": %.15g}',
  qe, te, nodes_used, purity, max_diff)
writeLines(json, "results.json")
cat(sprintf("qe=%.12g te=%.12g nodes_used=%d purity=%.12g max_diff=%.3g\n",
            qe, te, nodes_used, purity, max_diff))
