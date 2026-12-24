## ---------------------------------------------------------------------------
## Self-organizing map (Kohonen) on the iris data, double precision.
##
##   Rscript som.R
##
## Writes: weights.csv, nodes.csv, results.json
## Only base R is used (no Rcpp, no extra packages).
## ---------------------------------------------------------------------------

nrows_map <- 8L
ncols_map <- 5L
nnodes    <- nrows_map * ncols_map          # 40
nsteps    <- 10000L
n         <- 150L                           # flowers

## ---------------------------------------------------------------- read input
read_numbers <- function(path) {
  v <- read.csv(path, stringsAsFactors = FALSE)
  as.numeric(unlist(v[[1]]))
}

iris_raw <- read.csv("iris.csv", stringsAsFactors = FALSE)
species  <- as.character(iris_raw$Species)
Xraw     <- as.matrix(iris_raw[, 1:4])
storage.mode(Xraw) <- "double"

stopifnot(nrow(Xraw) == n, ncol(Xraw) == 4)
start_idx <- as.integer(read_numbers("start.csv"))   # 40 row numbers (0 based)
order_idx <- as.integer(read_numbers("order.csv"))   # 10000 row numbers
stopifnot(length(start_idx) == nnodes, length(order_idx) == nsteps,
          all(start_idx >= 0), all(start_idx < n),
          all(order_idx >= 0), all(order_idx < n))

## ------------------------------------------------------- 1. z-score (n, not n-1)
mu <- colMeans(Xraw)
sdv <- sqrt(colMeans(sweep(Xraw, 2L, mu, "-")^2))   # divide by n = 150
Z <- sweep(sweep(Xraw, 2L, mu, "-"), 2L, sdv, "/")
storage.mode(Z) <- "double"

## ------------------------------------------- 2. node geometry (row, column)
## Node k (0 .. 39) lies in row k div 5 and column k mod 5.
rows_of <- as.integer(seq(0L, nnodes - 1L) %/% ncols_map)
cols_of <- as.integer(seq(0L, nnodes - 1L) %%  ncols_map)

## --- order test on a small 3 x 4 pattern (R stores matrices column by column)
small_ncol <- 4L
M <- matrix(NA_real_, 3L, small_ncol)
for (k in 0:11) {
  r <- k %/% small_ncol; c <- k %% small_ncol
  M[r + 1L, c + 1L] <- k                       # write with (row, column)
}
for (k in 0:11) {                              # read back with (row, column)
  r <- k %/% small_ncol; c <- k %% small_ncol
  stopifnot(M[r + 1L, c + 1L] == k)
}
stopifnot(M[1, 1] == 0, M[1, 4] == 3, M[2, 1] == 4, M[3, 4] == 11)
## the same mapping used for the real map
stopifnot(rows_of[13] == 2L, cols_of[13] == 2L, rows_of[40] == 7L, cols_of[40] == 4L)
## neighbour test: node 12 (row 2, col 2) in an 8 x 5 grid -> 8 direct neighbours
cnt <- 0L
for (k in 0:39) {
  if (k == 12L) next
  if (abs(rows_of[k + 1L] - rows_of[13]) <= 1L && abs(cols_of[k + 1L] - cols_of[13]) <= 1L) {
    cnt <- cnt + 1L
  }
}
stopifnot(cnt == 8L, all(c(6, 7, 8, 11, 13, 16, 17, 18) ==
                         sort((0:39)[abs(rows_of - 2L) <= 1L & abs(cols_of - 2L) <= 1L &
                                   (0:39) != 12L])))

## --------------------------------------------------------- 3. training
## start weights of node k = z-scored values of flower start[k]
W0 <- Z[start_idx + 1L, , drop = FALSE]        # 40 x 4 matrix, row k = node k

## the two schedules, evaluated once per step
alpha_at <- function(t) 0.5 * (0.01 / 0.5)^(t / 9999)
sigma_at <- function(t) 3.0 * (0.5 / 3.0)^(t / 9999)

## ---- 3a. simple version: plain loops --------------------------------------
train_simple <- function() {
  W <- matrix(W0, nrow = nnodes, ncol = 4L)     # copy, 40 x 4
  for (t in 0:(nsteps - 1)) {
    x <- Z[order_idx[t + 1L] + 1L, ]            # one flower, 4 values (row numbers are 0 based)
    best <- 0L; bestd <- Inf
    for (k in 0:(nnodes - 1)) {                 # best matching unit
      wk <- W[k + 1L, ]
      d <- 0.0
      for (j in 1:4) { dd <- x[j] - wk[j]; d <- d + dd * dd }
      if (d < bestd) { bestd <- d; best <- k }  # ties -> lower node number
    }
    alpha <- alpha_at(t); sigma <- sigma_at(t)
    denom <- 2.0 * sigma * sigma
    br <- rows_of[best + 1L]; bc <- cols_of[best + 1L]
    for (k in 0:(nnodes - 1)) {
      d2  <- (rows_of[k + 1L] - br)^2 + (cols_of[k + 1L] - bc)^2
      coef <- alpha * exp(-d2 / denom)
      wk <- W[k + 1L, ]
      for (j in 1:4) wk[j] <- wk[j] + coef * (x[j] - wk[j])
      W[k + 1L, ] <- wk
    }
  }
  W
}

## ---- 3b. fast version: vectorised over the nodes --------------------------
train_fast <- function() {
  W <- matrix(W0, nrow = nnodes, ncol = 4L)
  for (t in 0:(nsteps - 1)) {
    x   <- Z[order_idx[t + 1L] + 1L, ]
    Xm  <- matrix(x, nrow = nnodes, ncol = 4L, byrow = TRUE)  # one flower per row
    dif <- Xm - W                                # 40 x 4, row k = node k
    D   <- dif[, 1]^2 + dif[, 2]^2 + dif[, 3]^2 + dif[, 4]^2   # same order as loop
    best <- which.min(D) - 1L                   # first minimum -> lowest node
    alpha <- alpha_at(t); sigma <- sigma_at(t)
    denom <- 2.0 * sigma * sigma
    d2  <- (rows_of - rows_of[best + 1L])^2 + (cols_of - cols_of[best + 1L])^2
    coef <- alpha * exp(-d2 / denom)            # 40-vector
    coefm <- matrix(coef, nrow = nnodes, ncol = 4L)   # one coef per row (node)
    W <- W + (Xm - W) * coefm                   # element wise
  }
  W
}

W_simple <- train_simple()
W_fast   <- train_fast()

## ------------------------------------------------- 4. compare the two runs
max_diff <- max(abs(W_simple - W_fast))
cat(sprintf("max_diff (simple vs fast) = %.6g\n", max_diff))
stopifnot(max_diff < 1e-9)

W <- W_fast                                     # final weights used below

## ------------------------------------------------------- 5. quality measures
Dall <- matrix(0.0, nrow = n, ncol = nnodes)
for (i in 1:n) {
  xi <- Z[i, ]
  for (k in 1:nnodes) {
    dd <- xi - W[k, ]
    Dall[i, k] <- dd[1]^2 + dd[2]^2 + dd[3]^2 + dd[4]^2
  }
}
best <- apply(Dall, 1L, which.min) - 1L         # first minimum -> lowest node
stopifnot(all(best >= 0L), all(best < nnodes))

best_node_of <- as.integer(best)                # node per flower, 0 based

## quantisation error: mean Euclidean distance flower -> best node
qe <- mean(sqrt(Dall[cbind(1:n, best_node_of + 1L)]))

## topological error: share of flowers whose best and second best are NOT
## neighbours (neighbour = rows and columns differ by at most 1)
te_not <- 0L
for (i in 1:n) {
  d <- Dall[i, ]
  b <- best_node_of[i]
  d[b + 1L] <- Inf
  s <- which.min(d) - 1L                        # second best node (0 based)
  stopifnot(s >= 0L, s < nnodes, s != b)
  if (!(abs(rows_of[b + 1L] - rows_of[s + 1L]) <= 1L &&
        abs(cols_of[b + 1L] - cols_of[s + 1L]) <= 1L)) {
    te_not <- te_not + 1L
  }
}
te <- te_not / n

## number of nodes that are the best node of at least one flower
nodes_used <- length(unique(best_node_of))

## purity: share of flowers in the most frequent species of their node
sp_codes <- as.integer(as.factor(species))      # alphabetical levels
pur <- 0L
for (k in 0:(nnodes - 1)) {
  who <- which(best_node_of == k)
  if (length(who) > 0) {
    cnt <- tabulate(sp_codes[who], nbins = length(unique(sp_codes)))
    pur <- pur + cnt[which.max(cnt)]            # first level on ties
  }
}
purity <- pur / n

## ---------------------------------------------------------- 6. write output
con <- file("weights.csv", "w")
writeLines("node,row,col,w1,w2,w3,w4", con)
for (k in 0:(nnodes - 1)) {
  writeLines(sprintf("%d,%d,%d,%.15g,%.15g,%.15g,%.15g",
                     k, rows_of[k], cols_of[k],
                     W[k + 1L, 1], W[k + 1L, 2], W[k + 1L, 3], W[k + 1L, 4]), con)
}
close(con)

con <- file("nodes.csv", "w")
writeLines("flower,node", con)
for (i in 0:(n - 1)) writeLines(sprintf("%d,%d", i, best_node_of[i + 1L]), con)
close(con)

json <- sprintf('{"qe": %.15g, "te": %.15g, "nodes_used": %d, "purity": %.15g, "max_diff": %.15g}',
                qe, te, nodes_used, purity, max_diff)
con <- file("results.json", "w")
writeLines(json, con)
close(con)

cat(sprintf("qe = %.6f  te = %.6f  nodes_used = %d  purity = %.6f\n",
            qe, te, nodes_used, purity))
cat("species levels:", paste(levels(as.factor(species)), collapse = ", "), "\n")
cat("done\n")