# Self-organizing map: 8 x 5 grid, 40 nodes, 4 features, 10000 steps.
# All indices in the specification are 0-based; R is 1-based, so +1 is used
# when indexing R vectors/matrices.

# --- Small pattern test for R matrix order (column-major storage) ---
# A 3 x 4 matrix filled by row must give m[1,2] == 2, m[2,1] == 5, m[3,4] == 12.
m_test <- matrix(1:12, nrow = 3, ncol = 4, byrow = TRUE)
stopifnot(m_test[1, 1] == 1, m_test[1, 2] == 2, m_test[1, 4] == 4,
          m_test[2, 1] == 5, m_test[3, 4] == 12)
# Node k (0-based) -> row = k %/% 5, col = k %% 5. Check the corners:
stopifnot((0 %/% 5) == 0 && (0 %% 5) == 0,
          (39 %/% 5) == 7 && (39 %% 5) == 4,
          (5 %/% 5) == 1 && (5 %% 5) == 0)

# --- Read inputs ---
iris <- read.csv("iris.csv", stringsAsFactors = FALSE)
start <- read.csv("start.csv")$flower
ord <- read.csv("order.csv")$flower
stopifnot(nrow(iris) == 150, length(start) == 40, length(ord) == 10000)

X_raw <- as.matrix(iris[, 1:4])  # 150 x 4, rows = flowers
storage.mode(X_raw) <- "double"

# --- 1. Z-score, population SD (divide by n = 150) ---
n <- 150L
mu <- colMeans(X_raw)
# population variance: mean of squared deviations
var_pop <- colMeans((X_raw - matrix(mu, nrow = n, ncol = 4, byrow = TRUE))^2)
sd_pop <- sqrt(var_pop)
X <- (X_raw - matrix(mu, nrow = n, ncol = 4, byrow = TRUE)) / matrix(sd_pop, nrow = n, ncol = 4, byrow = TRUE)

# Node coordinates (0-based), node k = 0..39
node_row <- (0:39) %/% 5L
node_col <- (0:39) %% 5L

# Initial weights: node k starts from flower start[k] (0-based -> +1)
W0 <- matrix(0, nrow = 40, ncol = 4)
for (k in 1:40) {
  for (j in 1:4) {
    W0[k, j] <- X[start[k] + 1, j]  # start[k] is the flower for node k-1
  }
}

# --- 2. Simple version: plain loops ---
train_simple <- function(W_init) {
  W <- W_init
  for (t in 0:9999) {
    x <- X[ord[t + 1] + 1, ]  # one flower
    # Best node: smallest squared Euclidean distance, ties -> lower node.
    best <- 1L
    best_d2 <- Inf
    for (k in 1:40) {
      d2 <- 0.0
      for (j in 1:4) {
        d <- x[j] - W[k, j]
        d2 <- d2 + d * d
      }
      if (d2 < best_d2) {  # strict: first (lowest) node wins ties
        best_d2 <- d2
        best <- k
      }
    }
    alpha <- 0.5 * (0.01 / 0.5)^(t / 9999)
    sigma <- 3 * (0.5 / 3)^(t / 9999)
    for (k in 1:40) {
      dr <- node_row[k] - node_row[best]
      dc <- node_col[k] - node_col[best]
      d2_grid <- dr * dr + dc * dc
      influence <- exp(-d2_grid / (2 * sigma * sigma))
      for (j in 1:4) {
        W[k, j] <- W[k, j] + alpha * influence * (x[j] - W[k, j])
      }
    }
  }
  W
}

# --- 3. Fast version: vectorised over nodes / features ---
train_fast <- function(W_init) {
  W <- W_init
  # Precompute grid squared distances between every pair of nodes (40 x 40).
  grid_d2 <- matrix(0, nrow = 40, ncol = 40)
  for (a in 1:40) {
    for (b in 1:40) {
      dr <- node_row[a] - node_row[b]
      dc <- node_col[a] - node_col[b]
      grid_d2[a, b] <- dr * dr + dc * dc
    }
  }
  for (t in 0:9999) {
    x <- X[ord[t + 1] + 1, ]
    # Squared distances of all nodes to x, in feature order 1..4.
    diffs <- W - matrix(x, nrow = 40, ncol = 4, byrow = TRUE)
    d2_vec <- rowSums(diffs * diffs)
    best <- which.min(d2_vec)  # first minimum: lowest node on ties
    alpha <- 0.5 * (0.01 / 0.5)^(t / 9999)
    sigma <- 3 * (0.5 / 3)^(t / 9999)
    influence <- exp(-grid_d2[, best] / (2 * sigma * sigma))
    # W[k, j] += alpha * influence[k] * (x[j] - W[k, j])
    W <- W + alpha * influence * (matrix(x, nrow = 40, ncol = 4, byrow = TRUE) - W)
  }
  W
}

W_simple <- train_simple(W0)
W_fast <- train_fast(W0)

max_diff <- max(abs(W_simple - W_fast))
# Use the fast version's final weights (the two should agree to ~machine precision).
W <- W_fast

# --- 4. Metrics with the final weights ---
# For each flower: squared distances to all nodes, best and second best.
bmu <- integer(n)
second <- integer(n)
dist_best <- numeric(n)
for (i in 1:n) {
  d2 <- numeric(40)
  for (k in 1:40) {
    s <- 0.0
    for (j in 1:4) {
      d <- X[i, j] - W[k, j]
      s <- s + d * d
    }
    d2[k] <- s
  }
  o <- order(d2)  # ascending; ties keep lower node first because d2 is indexed by node
  bmu[i] <- o[1]
  second[i] <- o[2]
  dist_best[i] <- sqrt(d2[o[1]])
}
qe <- mean(dist_best)

# Topographic error: best and second best are NOT neighbours
# (neighbour: |row diff| <= 1 AND |col diff| <= 1).
non_neigh <- 0L
for (i in 1:n) {
  dr <- abs(node_row[bmu[i]] - node_row[second[i]])
  dc <- abs(node_col[bmu[i]] - node_col[second[i]])
  if (dr > 1 || dc > 1) non_neigh <- non_neigh + 1L
}
te <- non_neigh / n
nodes_used <- length(unique(bmu))

# Purity: for each node, count of its most frequent species (one species only
# if tied), summed over nodes, divided by 150.
species <- iris$Species
purity_num <- 0L
for (k in 1:40) {
  members <- species[bmu == k]
  if (length(members) > 0) {
    tab <- table(members)
    purity_num <- purity_num + max(tab)
  }
}
purity <- purity_num / n

# --- 5. Write outputs ---
weights_df <- data.frame(
  node = 0:39,
  row = node_row,
  col = node_col,
  w1 = sprintf("%.15g", W[, 1]),
  w2 = sprintf("%.15g", W[, 2]),
  w3 = sprintf("%.15g", W[, 3]),
  w4 = sprintf("%.15g", W[, 4])
)
# sprintf gives character columns; write as-is (no quotes).
write.csv(weights_df, "weights.csv", row.names = FALSE, quote = FALSE)

nodes_df <- data.frame(flower = 0:149, node = bmu - 1L)
write.csv(nodes_df, "nodes.csv", row.names = FALSE, quote = FALSE)

json <- sprintf(
  '{"qe": %.15g, "te": %.15g, "nodes_used": %d, "purity": %.15g, "max_diff": %.15g}',
  qe, te, nodes_used, purity, max_diff
)
writeLines(json, "results.json")

cat(sprintf("qe=%.12g te=%.12g nodes_used=%d purity=%.12g max_diff=%.3g\n",
            qe, te, nodes_used, purity, max_diff))
