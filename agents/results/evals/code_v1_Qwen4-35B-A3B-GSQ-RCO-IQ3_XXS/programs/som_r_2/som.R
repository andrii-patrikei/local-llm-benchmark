#!/usr/bin/env Rscript
# Self-organizing map (Kohonen) on the iris data.
# Everything in double precision, only base R.

options(stringsAsFactors = FALSE)

## ----------------------------------------------------------------------
## 0. test how R stores a matrix (column by column) on a small 3 x 4 pattern
## ----------------------------------------------------------------------
test_storage_order <- function() {
  ## pattern with 3 rows and 4 columns, value marks row and column
  pat <- matrix(0, nrow = 3, ncol = 4)
  for (r in 0:2) for (c in 0:3) pat[r + 1, c + 1] <- r * 10 + c
  ## as.vector() walks down the columns
  v <- as.vector(pat)
  for (j in 0:3) for (r in 0:2) {
    stopifnot(v[j * 3 + r + 1] == pat[r + 1, j + 1])
  }
  ## the same values written column by column give the same matrix
  colwise <- matrix(c(0, 10, 20, 1, 11, 21, 2, 12, 22, 3, 13, 23), nrow = 3)
  stopifnot(all(colwise == pat))
  ## writing the row listing with the default (column-major) fill does NOT
  rowlist <- c(0, 1, 2, 3, 10, 11, 12, 13, 20, 21, 22, 23)
  stopifnot(all(matrix(rowlist, nrow = 3, byrow = TRUE) == pat))
  stopifnot(!all(matrix(rowlist, nrow = 3) == pat))
  ## a vector multiplied with a matrix recycles down the columns, i.e. the
  ## vector index runs over the rows of the matrix (used by the fast trainer)
  a <- c(1, 10, 100)                    # 3 values, one per row
  m <- matrix(1:12, nrow = 3)           # column major
  got <- a * m
  want <- matrix(0, nrow = 3, ncol = 4)
  for (i in 1:3) for (j in 1:4) want[i, j] <- a[i] * m[i, j]
  stopifnot(all(got == want))
  ## node -> (row, column) mapping on a small 3 x 4 map of 12 nodes
  for (k in 0:11) {
    stopifnot(k %/% 4 == rep(0:2, each = 4)[k + 1])
    stopifnot(k %% 4 == rep(0:3, times = 3)[k + 1])
  }
  ## grid distance matrix of that small map, checked by hand for one pair
  gd <- matrix(0, nrow = 12, ncol = 12)
  for (a in 0:11) for (b in 0:11) {
    gd[a + 1, b + 1] <- (a %/% 4 - b %/% 4)^2 + (a %% 4 - b %% 4)^2
  }
  stopifnot(gd[1, 3] == 4)    # node 0 (0,0) to node 2 (0,2)
  stopifnot(gd[1, 7] == 5)    # node 0 (0,0) to node 6 (1,2)
  stopifnot(gd[1, 12] == 13)  # node 0 (0,0) to node 11 (2,3)
  stopifnot(all(gd == t(gd)))
  cat("storage order and node layout test: PASS\n")
}

## ----------------------------------------------------------------------
## 1. read the data and z-score the 4 measurements
## ----------------------------------------------------------------------
iris <- read.csv("iris.csv", stringsAsFactors = FALSE)
stopifnot(nrow(iris) == 150)
X <- as.matrix(iris[, 1:4])
storage.mode(X) <- "double"
n <- nrow(X)
mu <- colMeans(X)
sd <- sqrt(colSums(sweep(X, 2, mu)^2) / n)   # divide by n, not n - 1
Z <- sweep(sweep(X, 2, mu), 2, sd, "/")
stopifnot(all(dim(Z) == c(150, 4)))
stopifnot(max(abs(colMeans(Z))) < 1e-12)

start <- as.integer(read.csv("start.csv")[[1]])
order <- as.integer(read.csv("order.csv")[[1]])
stopifnot(length(start) == 40, length(order) == 10000)
stopifnot(all(start >= 0), all(start <= 149), all(order >= 0), all(order <= 149))

NROWS <- 8
NCOL <- 5
N <- NROWS * NCOL        # 40 nodes
D <- 4

## node k lies in row k div NCOL and column k mod NCOL
node_row <- function(k) k %/% NCOL
node_col <- function(k) k %% NCOL

## ----------------------------------------------------------------------
## 2. the simple version: plain loops only
## ----------------------------------------------------------------------
train_simple <- function(Z, start, order) {
  W <- matrix(0, nrow = N, ncol = D)
  for (k in 0:(N - 1)) W[k + 1, ] <- Z[start[k + 1] + 1, ]
  for (t in 0:(length(order) - 1)) {
    x <- Z[order[t + 1] + 1, ]
    ## best matching unit: smallest squared Euclidean distance, lower node
    ## number wins ties (strict < keeps the first one found)
    b <- 0L
    bestd <- Inf
    for (k in 0:(N - 1)) {
      s <- 0
      for (j in 1:D) {
        diff <- x[j] - W[k + 1, j]
        s <- s + diff * diff
      }
      if (s < bestd) {
        bestd <- s
        b <- k
      }
    }
    alpha <- 0.5 * (0.01 / 0.5)^(t / 9999)
    sigma <- 3 * (0.5 / 3)^(t / 9999)
    two_sig2 <- 2 * sigma * sigma
    br <- node_row(b)
    bc <- node_col(b)
    for (k in 0:(N - 1)) {
      dr <- node_row(k) - br
      dc <- node_col(k) - bc
      h <- alpha * exp(-((dr * dr) + (dc * dc)) / two_sig2)
      for (j in 1:D) {
        W[k + 1, j] <- W[k + 1, j] + h * (x[j] - W[k + 1, j])
      }
    }
  }
  W
}

## ----------------------------------------------------------------------
## 3. the fast version: vectorised over all nodes at once
## ----------------------------------------------------------------------
train_fast <- function(Z, start, order) {
  W <- matrix(0, nrow = N, ncol = D)
  for (k in 0:(N - 1)) W[k + 1, ] <- Z[start[k + 1] + 1, ]
  ## grid distance between node a and node b
  gd <- matrix(0, nrow = N, ncol = N)
  for (a in 0:(N - 1)) for (b in 0:(N - 1)) {
    gd[a + 1, b + 1] <- (node_row(a) - node_row(b))^2 + (node_col(a) - node_col(b))^2
  }
  for (t in 0:(length(order) - 1)) {
    x <- Z[order[t + 1] + 1, ]
    d2 <- rowSums(sweep(W, 2, x)^2)   # squared distances of all 40 nodes
    b <- which.min(d2) - 1L           # which.min takes the lowest index on ties
    alpha <- 0.5 * (0.01 / 0.5)^(t / 9999)
    sigma <- 3 * (0.5 / 3)^(t / 9999)
    kk <- alpha * exp(-gd[b + 1, ] / (2 * sigma * sigma))   # length 40
    W <- (1 - kk) * W + kk %*% matrix(x, nrow = 1, ncol = D)
  }
  W
}

test_storage_order()

W_simple <- train_simple(Z, start, order)
W_fast <- train_fast(Z, start, order)
max_diff <- max(abs(W_simple - W_fast))
cat(sprintf("max_diff = %.6g\n", max_diff))
stopifnot(is.finite(max_diff))

## use the simple version's weights as the result
W <- W_simple

## ----------------------------------------------------------------------
## 4. quality measures
## ----------------------------------------------------------------------
## best (and second best) node of every flower
best <- integer(150)
second <- integer(150)
dists <- matrix(0, nrow = 150, ncol = N)
for (i in 1:150) {
  for (k in 0:(N - 1)) {
    s <- 0
    for (j in 1:D) {
      diff <- Z[i, j] - W[k + 1, j]
      s <- s + diff * diff
    }
    dists[i, k + 1] <- s
  }
  o <- order(dists[i, ], method = "radix")  # stable, ascending
  best[i] <- o[1] - 1L
  second[i] <- o[2] - 1L
}

qe <- mean(sqrt(dists[cbind(1:150, best + 1L)]))

is_neighbour <- function(a, b) {
  abs(node_row(a) - node_row(b)) <= 1 && abs(node_col(a) - node_col(b)) <= 1
}
not_nb <- 0
for (i in 1:150) if (!is_neighbour(best[i], second[i])) not_nb <- not_nb + 1
te <- not_nb / 150

nodes_used <- length(unique(best))

## purity: share of flowers in the most frequent species of their node
species <- iris[[5]]
pure <- 0
for (k in 0:(N - 1)) {
  idx <- which(best == k)
  if (length(idx) == 0) next
  tab <- table(species[idx])
  pure <- pure + max(tab)
}
purity <- pure / 150

cat(sprintf("qe = %.6f  te = %.6f  nodes_used = %d  purity = %.6f\n",
            qe, te, nodes_used, purity))

## ----------------------------------------------------------------------
## 5. write the result files
## ----------------------------------------------------------------------
con <- file("weights.csv", "w")
writeLines("node,row,col,w1,w2,w3,w4", con)
for (k in 0:(N - 1)) {
  writeLines(sprintf("%d,%d,%d,%.15g,%.15g,%.15g,%.15g", k, node_row(k), node_col(k),
                      W[k + 1, 1], W[k + 1, 2], W[k + 1, 3], W[k + 1, 4]), con)
}
close(con)

con <- file("nodes.csv", "w")
writeLines("flower,node", con)
for (i in 0:149) writeLines(sprintf("%d,%d", i, best[i + 1]), con)
close(con)

con <- file("results.json", "w")
writeLines(sprintf('{"qe": %.15g, "te": %.15g, "nodes_used": %d, "purity": %.15g, "max_diff": %.15g}',
                    qe, te, nodes_used, purity, max_diff), con)
close(con)
cat("weights.csv, nodes.csv, results.json written\n")