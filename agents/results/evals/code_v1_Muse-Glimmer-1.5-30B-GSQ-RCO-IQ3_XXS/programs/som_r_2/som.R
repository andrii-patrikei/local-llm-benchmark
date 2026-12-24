# Self-organizing map for iris data.
# Only base R (no extra packages).

# --- Small pattern test for R column-major storage (3 x 4) ---
# matrix(1:12, nrow=3, ncol=4) fills down column 1, then column 2, ...
# Hence element (row, col) should be (col-1)*3 + row.
pat <- matrix(1:12, nrow = 3, ncol = 4)
stopifnot(all(dim(pat) == c(3, 4)))
stopifnot(pat[1, 1] == 1, pat[2, 1] == 2, pat[3, 1] == 3,
          pat[1, 2] == 4, pat[2, 3] == 8, pat[3, 4] == 12)
# Therefore weights are stored explicitly as a 40 x 4 matrix
# (one row per node, one column per measurement) and row/col of
# each node are kept in separate vectors; no reshaping is relied on.

# --- Read inputs ---
iris <- read.csv("iris.csv", stringsAsFactors = FALSE)
X_raw <- as.matrix(iris[, 1:4])          # 150 x 4, columns in file order
species <- iris[, 5]                    # character vector, length 150
start <- read.csv("start.csv")$flower    # length 40, values 0..149
order_vec <- read.csv("order.csv")$flower # length 10000, values 0..149

n <- nrow(X_raw)  # 150
n_nodes <- 40
n_rows <- 8
n_cols <- 5

# --- Z-score: mean, sd dividing by n (population sd) ---
means <- colMeans(X_raw)
vars <- colMeans((X_raw - rep(means, each = n))^2)  # mean of squared dev.
# The rep above: column-major recycling - first n entries are col 1, etc.
# To be explicit and unambiguous, compute column by column instead:
vars <- numeric(4)
for (j in 1:4) {
  vars[j] <- mean((X_raw[, j] - means[j])^2)
}
sds <- sqrt(vars)
X <- matrix(0, nrow = n, ncol = 4)
for (j in 1:4) {
  X[, j] <- (X_raw[, j] - means[j]) / sds[j]
}

# Node positions: node k (0-based), row = k %/% 5, col = k %% 5
rows <- integer(n_nodes)
cols <- integer(n_nodes)
for (k in 0:(n_nodes - 1)) {
  rows[k + 1] <- k %/% n_cols
  cols[k + 1] <- k %% n_cols
}

# Initial weights: node k gets z-scored values of flower start[k]
init_w <- matrix(0, nrow = n_nodes, ncol = 4)
for (k in 0:(n_nodes - 1)) {
  for (j in 1:4) {
    init_w[k + 1, j] <- X[start[k + 1] + 1, j]
  }
}

# --- Simple version: plain loops ---
train_simple <- function() {
  w <- init_w
  for (t in 0:9999) {
    x <- X[order_vec[t + 1] + 1, ]  # length-4 vector
    # Best node: smallest squared distance, tie -> lower node number.
    best <- 0
    best_d2 <- Inf
    for (k in 0:(n_nodes - 1)) {
      d2 <- 0
      for (j in 1:4) {
        diff <- x[j] - w[k + 1, j]
        d2 <- d2 + diff * diff
      }
      if (d2 < best_d2) {  # strict: keeps lower node on ties
        best_d2 <- d2
        best <- k
      }
    }
    frac <- t / 9999
    alpha <- 0.5 * (0.01 / 0.5)^frac
    sigma <- 3 * (0.5 / 3)^frac
    for (k in 0:(n_nodes - 1)) {
      dr <- rows[k + 1] - rows[best + 1]
      dc <- cols[k + 1] - cols[best + 1]
      d2g <- dr * dr + dc * dc
      neigh <- alpha * exp(-d2g / (2 * sigma * sigma))
      for (j in 1:4) {
        w[k + 1, j] <- w[k + 1, j] + neigh * (x[j] - w[k + 1, j])
      }
    }
  }
  w
}

# --- Fast version: vectorised ---
train_fast <- function() {
  w <- init_w
  # Precompute grid squared distances d2_grid[k, b] (1-based indices).
  d2_grid <- matrix(0, nrow = n_nodes, ncol = n_nodes)
  for (k in 1:n_nodes) {
    for (b in 1:n_nodes) {
      d2_grid[k, b] <- (rows[k] - rows[b])^2 + (cols[k] - cols[b])^2
    }
  }
  for (t in 0:9999) {
    x <- X[order_vec[t + 1] + 1, ]
    # diff[k, j] = x[j] - w[k, j]; sweep over columns (margin 2).
    diff <- sweep(w, 2, x, "-") * -1  # w - x, then negate -> x - w
    # Actually sweep(w,2,x,"-") gives w - x; negating gives x - w.
    d2 <- rowSums(diff * diff)
    best <- which.min(d2)  # first minimum = lowest node number
    frac <- t / 9999
    alpha <- 0.5 * (0.01 / 0.5)^frac
    sigma <- 3 * (0.5 / 3)^frac
    factor <- alpha * exp(-d2_grid[, best] / (2 * sigma * sigma))
    # w[k, j] += factor[k] * diff[k, j]
    w <- w + diff * outer(factor, rep(1, 4))
  }
  w
}

w_simple <- train_simple()
w_fast <- train_fast()

# --- Compare final weights ---
max_diff <- max(abs(w_simple - w_fast))
cat(sprintf("max_diff = %.15g\n", max_diff))

# Use the fast version's final weights for all reported metrics.
w <- w_fast

# --- Metrics: best / second-best node for every flower ---
best_node <- integer(n)
second_node <- integer(n)
dist_best <- numeric(n)
for (i in 1:n) {
  x <- X[i, ]
  d2 <- numeric(n_nodes)
  for (k in 1:n_nodes) {
    d2[k] <- sum((x - w[k, ])^2)
  }
  # Order by distance, then by node number (tie-break).
  ord <- order(d2, seq_len(n_nodes))
  best_node[i] <- ord[1] - 1
  second_node[i] <- ord[2] - 1
  dist_best[i] <- sqrt(d2[ord[1]])
}
qe <- mean(dist_best)

# Topographic error: best and second-best not neighbours
# (neighbour if both row and col differ by at most 1).
te_count <- 0
for (i in 1:n) {
  b <- best_node[i] + 1
  s <- second_node[i] + 1
  if (abs(rows[b] - rows[s]) > 1 || abs(cols[b] - cols[s]) > 1) {
    te_count <- te_count + 1
  }
}
te <- te_count / n
nodes_used <- length(unique(best_node))

# Purity: share belonging to most frequent species of their node
purity_count <- 0
for (k in 0:(n_nodes - 1)) {
  idx <- which(best_node == k)
  if (length(idx) > 0) {
    purity_count <- purity_count + max(table(species[idx]))
  }
}
purity <- purity_count / n

cat(sprintf("qe=%.15g te=%.15g nodes_used=%d purity=%.15g\n",
            qe, te, nodes_used, purity))

# --- Write weights.csv ---
con <- file("weights.csv", open = "w")
writeLines("node,row,col,w1,w2,w3,w4", con)
for (k in 0:(n_nodes - 1)) {
  writeLines(sprintf("%d,%d,%d,%.15g,%.15g,%.15g,%.15g",
                     k, rows[k + 1], cols[k + 1],
                     w[k + 1, 1], w[k + 1, 2], w[k + 1, 3], w[k + 1, 4]), con)
}
close(con)

# --- Write nodes.csv ---
con <- file("nodes.csv", open = "w")
writeLines("flower,node", con)
for (i in 0:(n - 1)) {
  writeLines(sprintf("%d,%d", i, best_node[i + 1]), con)
}
close(con)

# --- Write results.json ---
con <- file("results.json", open = "w")
writeLines(sprintf('{"qe": %.15g, "te": %.15g, "nodes_used": %d, "purity": %.15g, "max_diff": %.15g}',
                  qe, te, nodes_used, purity, max_diff), con)
close(con)
