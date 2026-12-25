# Self-organizing map (8 x 5 = 40 nodes), double precision.
# Only base R is used.

# --- Small 3 x 4 pattern: check R's column-by-column matrix order ---
# matrix(1:12, nrow=3) fills down the first column, then the second, etc.
pat <- matrix(1:12, nrow = 3, ncol = 4)
stopifnot(
  pat[1, 1] == 1, pat[2, 1] == 2, pat[3, 1] == 3,   # first column: 1,2,3
  pat[1, 2] == 4, pat[2, 2] == 5, pat[3, 2] == 6,   # second column: 4,5,6
  pat[1, 4] == 10, pat[3, 4] == 12,                  # last column: 10,11,12
  nrow(pat) == 3, ncol(pat) == 4
)
# So in all code below, W[k, j] is node k, dimension j, and rows/columns
# of the grid are computed explicitly from k, never inferred from fill order.

# --- Read inputs ---
iris <- read.csv("iris.csv", stringsAsFactors = FALSE)
start <- read.csv("start.csv")$flower
ord <- read.csv("order.csv")$flower

n <- nrow(iris)          # 150
nrows <- 8L; ncols <- 5L; n_nodes <- 40L; n_dim <- 4L
n_steps <- 10000L

# Raw measurements (columns 1..4), as a 150 x 4 matrix.
raw <- matrix(0, nrow = n, ncol = n_dim)
for (j in 1:n_dim) raw[, j] <- as.numeric(iris[[j]])

# --- 1. Z-score, population SD (divide by n, not n-1) ---
means <- colMeans(raw)
sds <- numeric(n_dim)
for (j in 1:n_dim) {
  d <- raw[, j] - means[j]
  sds[j] <- sqrt(sum(d * d) / n)
}
X <- matrix(0, nrow = n, ncol = n_dim)
for (j in 1:n_dim) X[, j] <- (raw[, j] - means[j]) / sds[j]

# Grid coordinates of node k (0-based), stored 1-based in R vectors.
node_row <- integer(n_nodes)
node_col <- integer(n_nodes)
for (k in 0:(n_nodes - 1)) {
  node_row[k + 1] <- k %/% ncols
  node_col[k + 1] <- k %% ncols
}

# Initial weights: node k (0-based) = z-scored flower start[k].
W0 <- matrix(0, nrow = n_nodes, ncol = n_dim)
for (k in 0:(n_nodes - 1)) {
  fl <- start[k + 1] + 1L          # 0-based flower -> 1-based row
  for (j in 1:n_dim) W0[k + 1, j] <- X[fl, j]
}

# --- 2. Simple version: plain loops ---
train_simple <- function() {
  W <- W0
  for (t in 0:(n_steps - 1)) {
    x <- X[ord[t + 1] + 1L, ]
    # Best node: smallest squared Euclidean distance; tie -> lower node number.
    b <- 1L
    best_d2 <- 0
    for (k in 1:n_nodes) {
      d2 <- 0
      for (j in 1:n_dim) {
        diff <- x[j] - W[k, j]
        d2 <- d2 + diff * diff
      }
      if (k == 1 || d2 < best_d2) { best_d2 <- d2; b <- k }
    }
    alpha <- 0.5 * (0.01 / 0.5)^(t / 9999)
    sigma <- 3 * (0.5 / 3)^(t / 9999)
    for (k in 1:n_nodes) {
      dr <- node_row[k] - node_row[b]
      dc <- node_col[k] - node_col[b]
      d2 <- dr * dr + dc * dc
      fac <- alpha * exp(-d2 / (2 * sigma * sigma))
      for (j in 1:n_dim) {
        W[k, j] <- W[k, j] + fac * (x[j] - W[k, j])
      }
    }
  }
  W
}

# --- 3. Fast version: vectorised over nodes / dimensions ---
train_fast <- function() {
  W <- W0
  for (t in 0:(n_steps - 1)) {
    x <- X[ord[t + 1] + 1L, ]
    # Squared distances to all nodes; which.min returns the first (lowest
    # node number) in case of a tie.
    diff <- W - matrix(x, nrow = n_nodes, ncol = n_dim, byrow = TRUE)
    d2_nodes <- rowSums(diff * diff)
    b <- which.min(d2_nodes)          # 1-based
    alpha <- 0.5 * (0.01 / 0.5)^(t / 9999)
    sigma <- 3 * (0.5 / 3)^(t / 9999)
    d2_grid <- (node_row - node_row[b])^2 + (node_col - node_col[b])^2
    fac <- alpha * exp(-d2_grid / (2 * sigma * sigma))   # length 40
    # fac_mat[i, j] = fac[i] for every dimension j (column-wise fill
    # repeats fac in each column).
    fac_mat <- matrix(fac, nrow = n_nodes, ncol = n_dim)
    W <- W + fac_mat * (matrix(x, nrow = n_nodes, ncol = n_dim, byrow = TRUE) - W)
  }
  W
}

W_simple <- train_simple()
W_fast <- train_fast()

# Largest absolute difference between the two final weight sets.
max_diff <- max(abs(W_simple - W_fast))
W <- W_fast   # final weights used for all metrics below

# --- 4. Metrics with the final weights ---
# Best and second-best node for every flower (distance order, ties by node
# number: order() on distance then node index).
best_node <- integer(n)
second_node <- integer(n)
qe_dist <- numeric(n)
for (i in 1:n) {
  diff <- W - matrix(X[i, ], nrow = n_nodes, ncol = n_dim, byrow = TRUE)
  d <- sqrt(rowSums(diff * diff))
  # Order by distance, then by node number (1..40); first = best, second = 2nd.
  o <- order(d, seq_len(n_nodes))
  best_node[i] <- o[1] - 1L          # back to 0-based
  second_node[i] <- o[2] - 1L
  qe_dist[i] <- d[o[1]]
}
qe <- mean(qe_dist)

# Topographic error: best and second-best are NOT neighbours
# (neighbour = |row diff| <= 1 and |col diff| <= 1, diagonal counts).
te_count <- 0L
for (i in 1:n) {
  b <- best_node[i] + 1L; s <- second_node[i] + 1L
  if (!(abs(node_row[b] - node_row[s]) <= 1 && abs(node_col[b] - node_col[s]) <= 1)) {
    te_count <- te_count + 1L
  }
}
te <- te_count / n

nodes_used <- length(unique(best_node))

# Purity: per node, the most frequent species (first in appearance order
# among tied species); share of flowers matching that species.
species <- as.character(iris$Species)
# Order species by first appearance in the data.
species_order <- unique(species)
purity_count <- 0L
for (k in 0:(n_nodes - 1)) {
  members <- which(best_node == k)
  if (length(members) == 0) next
  counts <- sapply(species_order, function(s) sum(species[members] == s))
  dominant <- species_order[which.max(counts)]   # first max -> one species only
  purity_count <- purity_count + sum(species[members] == dominant)
}
purity <- purity_count / n

# --- 5. Outputs ---
# weights.csv: node,row,col,w1,w2,w3,w4, nodes 0..39, >= 12 significant digits.
lines <- character(0)
lines <- c(lines, "node,row,col,w1,w2,w3,w4")
for (k in 0:(n_nodes - 1)) {
  vals <- sprintf("%.15g", W[k + 1, 1:n_dim])
  lines <- c(lines, sprintf("%d,%d,%d,%s,%s,%s,%s",
                            k, node_row[k + 1], node_col[k + 1],
                            vals[1], vals[2], vals[3], vals[4]))
}
writeLines(lines, "weights.csv")

lines <- c("flower,node")
for (i in 0:(n - 1)) lines <- c(lines, sprintf("%d,%d", i, best_node[i + 1]))
writeLines(lines, "nodes.csv")

json <- sprintf(
  '{"qe": %.15g, "te": %.15g, "nodes_used": %d, "purity": %.15g, "max_diff": %.15g}',
  qe, te, nodes_used, purity, max_diff
)
writeLines(json, "results.json")

cat(sprintf("qe=%.12g te=%.12g nodes_used=%d purity=%.12g max_diff=%.3g\n",
            qe, te, nodes_used, purity, max_diff))
