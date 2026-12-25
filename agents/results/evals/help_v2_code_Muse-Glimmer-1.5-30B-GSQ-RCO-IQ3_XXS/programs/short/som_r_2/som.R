# Self-organizing map: 8 x 5 grid, 40 nodes.
# Double precision. Simple (plain loops) and fast (vectorised) versions
# are both trained and compared.

# --- Sanity test for R matrix storage order (3 x 4 pattern) ---
# R stores matrices column by column: matrix(1:12, nrow=3, ncol=4)
# fills column 1 first, then column 2, etc. Verify explicitly so that
# row/column indexing below is unambiguous.
m_test <- matrix(1:12, nrow = 3, ncol = 4)   # column-major fill
stopifnot(m_test[1, 1] == 1, m_test[2, 1] == 2, m_test[3, 1] == 3,
          m_test[1, 2] == 4, m_test[3, 4] == 12)
m_test2 <- matrix(1:12, nrow = 3, ncol = 4, byrow = TRUE)
stopifnot(m_test2[1, 1] == 1, m_test2[1, 2] == 2, m_test2[3, 4] == 12)

# --- Read inputs ---
iris <- read.csv("iris.csv", stringsAsFactors = FALSE)
start_df <- read.csv("start.csv")
order_df <- read.csv("order.csv")
start_idx <- start_df$flower
order_idx <- order_df$flower
stopifnot(length(start_idx) == 40L, length(order_idx) == 10000L,
          nrow(iris) == 150L)

X_raw <- as.matrix(iris[, c("Sepal.Length", "Sepal.Width",
                            "Petal.Length", "Petal.Width")])
storage.mode(X_raw) <- "double"
n <- nrow(X_raw)

# 1. Z-score: minus mean, divided by sd with divisor n (not n-1).
means <- colMeans(X_raw)
# population sd: sqrt(mean((x-mean)^2))
sds <- sqrt(colMeans((X_raw - matrix(means, nrow = n, ncol = 4,
                                     byrow = TRUE))^2))
# Simpler explicit computation to avoid any ambiguity:
sds <- numeric(4)
for (j in 1:4) {
  mu <- mean(X_raw[, j])
  sds[j] <- sqrt(sum((X_raw[, j] - mu)^2) / n)
}
X <- matrix(0.0, nrow = n, ncol = 4)
for (j in 1:4) {
  X[, j] <- (X_raw[, j] - means[j]) / sds[j]
}

# --- Grid geometry ---
n_rows <- 8L
n_cols <- 5L
n_nodes <- 40L
node_row <- integer(n_nodes)
node_col <- integer(n_nodes)
for (k in 0:39) {
  node_row[k + 1] <- k %/% 5L
  node_col[k + 1] <- k %% 5L
}

# Initial weights: node k (0-based) = z-scored flower start[k].
# Store as a list of numeric vectors (simple version) and as a
# 40 x 4 matrix with nodes as rows (fast version).
W_simple <- vector("list", n_nodes)
for (k in 0:39) {
  W_simple[[k + 1]] <- X[start_idx[k + 1] + 1, , drop = FALSE] # 1 x 4 row
  # Convert row to plain length-4 vector in feature order.
  W_simple[[k + 1]] <- as.numeric(X[start_idx[k + 1] + 1, ])
}
W_fast <- matrix(0.0, nrow = n_nodes, ncol = 4)
for (k in 0:39) {
  W_fast[k + 1, ] <- X[start_idx[k + 1] + 1, ]
}

# Precompute grid squared distances d2 between every pair of nodes
# (rows = source node, cols = target node, 1-based indices).
d2_grid <- matrix(0.0, nrow = n_nodes, ncol = n_nodes)
for (a in 1:n_nodes) {
  for (b in 1:n_nodes) {
    dr <- node_row[a] - node_row[b]
    dc <- node_col[a] - node_col[b]
    d2_grid[a, b] <- dr * dr + dc * dc
  }
}

# --- Simple version: plain loops ---
train_simple <- function() {
  W <- W_simple
  for (t in 0:9999) {
    x <- as.numeric(X[order_idx[t + 1] + 1, ])
    # Best node: smallest squared Euclidean distance, tie -> lower number.
    best <- 1L
    best_dist <- Inf
    for (k in 1:n_nodes) {
      d <- 0.0
      for (j in 1:4) {
        diff <- x[j] - W[[k]][j]
        d <- d + diff * diff
      }
      if (d < best_dist) {   # strict: keeps lower k on ties
        best_dist <- d
        best <- k
      }
    }
    frac <- t / 9999
    alpha <- 0.5 * (0.01 / 0.5)^frac
    sigma <- 3 * (0.5 / 3)^frac
    for (k in 1:n_nodes) {
      dr <- node_row[k] - node_row[best]
      dc <- node_col[k] - node_col[best]
      d2 <- dr * dr + dc * dc
      factor <- alpha * exp(-d2 / (2 * sigma * sigma))
      for (j in 1:4) {
        W[[k]][j] <- W[[k]][j] + factor * (x[j] - W[[k]][j])
      }
    }
  }
  W
}

# --- Fast version: vectorised ---
train_fast <- function() {
  W <- W_fast
  for (t in 0:9999) {
    x <- X[order_idx[t + 1] + 1, ]
    # Squared distances from x to all nodes (vectorised).
    # diffs is 40 x 4 (node rows); column-major storage is handled
    # by matrix operations, not by manual indexing.
    diffs <- matrix(x, nrow = n_nodes, ncol = 4, byrow = TRUE) - W
    dist2 <- rowSums(diffs * diffs)
    best <- which.min(dist2)   # first minimum -> lower node number
    frac <- t / 9999
    alpha <- 0.5 * (0.01 / 0.5)^frac
    sigma <- 3 * (0.5 / 3)^frac
    neigh <- exp(-d2_grid[, best] / (2 * sigma * sigma))
    # neigh is length 40; outer() gives 40 x 4 with each row = neigh[k].
    W <- W + alpha * outer(neigh, rep(1.0, 4)) * (matrix(x, nrow = n_nodes,
                                                          ncol = 4,
                                                          byrow = TRUE) - W)
  }
  W
}

W_simple_final <- train_simple()
W_fast_final <- train_fast()

# Convert simple result to a 40 x 4 matrix (nodes as rows).
W_simple_mat <- matrix(0.0, nrow = n_nodes, ncol = 4)
for (k in 1:n_nodes) W_simple_mat[k, ] <- W_simple_final[[k]]

max_diff <- max(abs(W_simple_mat - W_fast_final))
cat(sprintf("max_diff = %.15g\n", max_diff))

# Use the fast version's final weights for outputs / metrics.
W <- W_fast_final

# --- Final evaluation: best node per flower ---
best_node <- integer(n)
for (i in 1:n) {
  diffs <- matrix(X[i, ], nrow = n_nodes, ncol = 4, byrow = TRUE) - W
  dist2 <- rowSums(diffs * diffs)
  best_node[i] <- which.min(dist2) - 1L   # 0-based node number
  # Store distances for reuse below via attributes? Recompute in metric loops
  # to keep code straightforward.
}

# qe: mean Euclidean distance to best node.
qe <- 0.0
for (i in 1:n) {
  d <- 0.0
  for (j in 1:4) {
    diff <- X[i, j] - W[best_node[i] + 1, j]
    d <- d + diff * diff
  }
  qe <- qe + sqrt(d)
}
qe <- qe / n

# te: share whose best and second-best nodes are not neighbours
# (rows and columns differ by at most 1, diagonal counts).
te_count <- 0L
for (i in 1:n) {
  diffs <- matrix(X[i, ], nrow = n_nodes, ncol = 4, byrow = TRUE) - W
  dist2 <- rowSums(diffs * diffs)
  # Order by distance, then node number (lower first on ties).
  ord <- order(dist2, seq_len(n_nodes))
  b1 <- ord[1]
  b2 <- ord[2]
  if (abs(node_row[b1] - node_row[b2]) > 1L ||
      abs(node_col[b1] - node_col[b2]) > 1L) {
    te_count <- te_count + 1L
  }
}
te <- te_count / n

nodes_used <- length(unique(best_node))

# purity: share belonging to the most frequent species of their node.
# Tie-break: first species in alphabetical order (setosa, versicolor,
# virginica) among those with maximal count.
species <- iris$Species
species_levels <- sort(unique(species))
modal_species <- character(n_nodes)
for (k in 1:n_nodes) {
  cnt <- integer(length(species_levels))
  for (s in seq_along(species_levels)) {
    cnt[s] <- sum(best_node == (k - 1L) & species == species_levels[s])
  }
  modal_species[k] <- species_levels[which.max(cnt)]  # first max
}
purity_count <- 0L
for (i in 1:n) {
  if (species[i] == modal_species[best_node[i] + 1]) {
    purity_count <- purity_count + 1L
  }
}
purity <- purity_count / n

# --- Write outputs ---
# weights.csv: node,row,col,w1,w2,w3,w4 (node 0..39, >=12 sig digits)
lines <- c("node,row,col,w1,w2,w3,w4")
for (k in 0:39) {
  vals <- sprintf("%.15g", W[k + 1, ])
  lines <- c(lines, paste(k, node_row[k + 1], node_col[k + 1],
                          vals[1], vals[2], vals[3], vals[4], sep = ","))
}
writeLines(lines, "weights.csv")

lines2 <- c("flower,node")
for (i in 0:149) {
  lines2 <- c(lines2, paste(i, best_node[i + 1], sep = ","))
}
writeLines(lines2, "nodes.csv")

json <- sprintf('{"qe": %.15g, "te": %.15g, "nodes_used": %d, "purity": %.15g, "max_diff": %.15g}',
                qe, te, nodes_used, purity, max_diff)
writeLines(json, "results.json")
cat(json, "\n")
