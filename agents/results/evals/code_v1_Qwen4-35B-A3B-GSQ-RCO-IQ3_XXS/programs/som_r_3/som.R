## Self-organizing map (SOM) for the iris data.
## Only base R.  Everything is done in double precision.
## The whole training is done twice: once with plain loops (simple) and
## once vectorised (fast).  The two final weight matrices are compared.

options(stringsAsFactors = FALSE)

NROW_MAP <- 8L
NCOL_MAP <- 5L
NNODES   <- NROW_MAP * NCOL_MAP          # 40
STEPS    <- 10000L
A0       <- 0.5
ALPHA_END <- 0.01                        # alpha(0) = 0.5, alpha(9999) = 0.01
SIG0     <- 3.0
SIG_END  <- 0.5                          # sigma(0) = 3, sigma(9999) = 0.5

## ---------------------------------------------------------------- input ----
iris <- read.csv("iris.csv", header = TRUE, check.names = FALSE)
stopifnot(nrow(iris) == 150L, ncol(iris) == 5L)
names(iris) <- c("Sepal.Length", "Sepal.Width", "Petal.Length", "Petal.Width", "Species")
X <- matrix(as.numeric(as.matrix(iris[, 1:4])), nrow = 150L, ncol = 4L)
species <- as.character(iris[["Species"]])

start_tab <- read.csv("start.csv", header = TRUE)
stopifnot(nrow(start_tab) == NNODES)
start_idx <- as.integer(start_tab[[1L]])            # flowers counted from 0
stopifnot(!any(is.na(start_idx)), min(start_idx) >= 0L, max(start_idx) <= 149L)

order_tab <- read.csv("order.csv", header = TRUE)
stopifnot(nrow(order_tab) == STEPS)
order_idx <- as.integer(order_tab[[1L]])
stopifnot(!any(is.na(order_idx)), min(order_idx) >= 0L, max(order_idx) <= 149L)

## ------------------------------------- test: rows / columns of a matrix ----
## R stores a matrix column by column, so a "node number" walking through the
## linear memory of a matrix is NOT the same as walking row by row.
## Test the intended numbering (row = k div ncol, col = k mod ncol) on a 3 x 4
## pattern before it is used on the 8 x 5 map.
A <- matrix(0, nrow = 3L, ncol = 4L)
for (i in 0:2) for (j in 0:3) A[i + 1L, j + 1L] <- i * 4 + j
row_of <- integer(12); col_of <- integer(12)
for (k in 0:11) {
  row_of[k + 1L] <- k %/% 4L
  col_of[k + 1L] <- k %%  4L
  stopifnot(A[row_of[k + 1L] + 1L, col_of[k + 1L] + 1L] == k)   # node -> cell
}
stopifnot(all(A[cbind(row_of + 1L, col_of + 1L)] == 0:11))
## a linear (column-major) walk gives a DIFFERENT order -> shows the test bites
lin <- as.vector(A)                                 # column-major: 0,4,8,1,5,9,...
stopifnot(all(lin == c(0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11)))
stopifnot(!identical(lin, A[cbind(row_of + 1L, col_of + 1L)]))
cat("order test (3 x 4 pattern): row-major node numbering ok, ",
    "column-major walk differs (test is meaningful)\n", sep = "")

## the same mapping for the real map
node_row <- integer(NNODES); node_col <- integer(NNODES)
for (k in 0:(NNODES - 1L)) {
  node_row[k + 1L] <- k %/% NCOL_MAP
  node_col[k + 1L] <- k %%  NCOL_MAP
}
stopifnot(max(node_row) == 7L, max(node_col) == 4L, !anyDuplicated(paste(node_row, node_col)))

## ------------------------------------------------------- 1) z-scores -----
mu <- colSums(X) / 150
dev <- X - matrix(mu, nrow = 150L, ncol = 4L, byrow = TRUE)
sdn <- sqrt(colSums(dev^2) / 150)                  # divide by n = 150
Z <- dev / matrix(sdn, nrow = 150L, ncol = 4L, byrow = TRUE)
stopifnot(max(abs(colSums(Z) / 150)) < 1e-12,
          max(abs(sqrt(colSums(Z^2) / 150) - 1)) < 1e-12)
## the sample sd (n-1) is NOT used: check that it differs from the population sd
sd_n_minus1 <- apply(X, 2, sd)
cat("z-score check: max |mean| = ", max(abs(colSums(Z)/150)),
    ", max |sd-1| = ", max(abs(sqrt(colSums(Z^2)/150) - 1)),
    ", population sd used (sd_n1 differs by ", max(abs(sd_n_minus1 - sdn)), ")\n", sep = "")

## ------------------------------------------------------- training --------
## both versions share the same node coordinates and the same start weights
start_W <- matrix(0, nrow = NNODES, ncol = 4L)
for (k in 0:(NNODES - 1L)) start_W[k + 1L, ] <- Z[start_idx[k + 1L] + 1L, ]

## squared distance table, always accumulated in the order j = 1..4
d2_table <- function(W, x) {
  nc <- ncol(W)
  s <- numeric(nrow(W))
  for (j in 1:nc) { dd <- W[, j] - x[j]; s <- s + dd * dd }   # ((0+d1)+d2)+d3)+d4
  s
}

## --- simple version: plain loops, one flower at a time -------------------
train_simple <- function() {
  W <- start_W
  for (t in 0:(STEPS - 1L)) {
    x <- Z[order_idx[t + 1L] + 1L, ]
    ## best unit: smallest squared distance, lower node number on a tie
    b <- 0L; bd <- Inf
    for (k in 0:(NNODES - 1L)) {
      d <- 0
      for (j in 1:4) { dd <- x[j] - W[k + 1L, j]; d <- d + dd * dd }
      if (k == 0L || d < bd) { bd <- d; b <- k }
    }
    alpha <- A0 * (ALPHA_END / A0) ^ (t / (STEPS - 1L))
    sigma <- SIG0 * (SIG_END / SIG0) ^ (t / (STEPS - 1L))
    sq <- sigma * sigma
    den <- 2 * sq
    br <- node_row[b + 1L]; bc <- node_col[b + 1L]
    for (k in 0:(NNODES - 1L)) {
      dr <- node_row[k + 1L] - br
      dc <- node_col[k + 1L] - bc
      h <- exp(-(dr * dr + dc * dc) / den)
      for (j in 1:4) W[k + 1L, j] <- W[k + 1L, j] + alpha * h * (x[j] - W[k + 1L, j])
    }
  }
  W
}

## --- fast version: vectorised over the 40 nodes --------------------------
## neighbour table D[k, b] = (row k - row b)^2 + (col k - col b)^2
D <- matrix(0, nrow = NNODES, ncol = NNODES)
for (k in 0:(NNODES - 1L)) for (b in 0:(NNODES - 1L)) {
  dr <- node_row[k + 1L] - node_row[b + 1L]
  dc <- node_col[k + 1L] - node_col[b + 1L]
  D[k + 1L, b + 1L] <- dr * dr + dc * dc
}

train_fast <- function() {
  W <- start_W
  for (t in 0:(STEPS - 1L)) {
    x <- Z[order_idx[t + 1L] + 1L, ]
    Zrows <- matrix(x, nrow = NNODES, ncol = 4L, byrow = TRUE)
    d2 <- d2_table(W, x)
    b <- which.min(d2) - 1L                         # first minimum = lowest node
    alpha <- A0 * (ALPHA_END / A0) ^ (t / (STEPS - 1L))
    sigma <- SIG0 * (SIG_END / SIG0) ^ (t / (STEPS - 1L))
    den <- 2 * (sigma * sigma)
    h <- exp(-D[, b + 1L] / den)
    W <- W + alpha * h * (Zrows - W)
  }
  W
}

## small sanity tests of the two building blocks ---------------------------
## (a) decay of alpha and sigma at the two ends
stopifnot(abs(A0 * (ALPHA_END / A0)^(0 / 9999) - 0.5) < 1e-15)
stopifnot(abs(A0 * (ALPHA_END / A0)^(9999 / 9999) - 0.01) < 1e-15)
stopifnot(abs(SIG0 * (SIG_END / SIG0)^(0 / 9999) - 3) < 1e-15)
stopifnot(abs(SIG0 * (SIG_END / SIG0)^(9999 / 9999) - 0.5) < 1e-15)
## (b) tie breaking: two nodes at the same distance -> the lower one wins
Wt <- rbind(c(1, 0), c(1, 0), c(-2, 0))
xt <- c(0, 0)
dtt <- d2_table(Wt, xt)
stopifnot(which.min(dtt) == 1L)                     # nodes 0 and 1 tie, 0 wins
## (c) neighbour table: node 0 (0,0) and node 6 (1,1) are neighbours, 0 and 12 not
stopifnot(D[1L, 7L] == 2, D[1L, 13L] == 8, D[1L, 2L] == 1, D[1L, 6L] == 1)

t0 <- proc.time()
W_simple <- train_simple()
t1 <- proc.time()
W_fast <- train_fast()
t2 <- proc.time()

max_diff <- max(abs(W_simple - W_fast))
stopifnot(max_diff < 1e-9)
cat("simple version: ", round(t1["elapsed"] - t0["elapsed"], 2), " s,  ",
    "fast version: ", round(t2["elapsed"] - t1["elapsed"], 2), " s\n", sep = "")
cat("max |simple - fast| in the final weights = ", sprintf("%.3e", max_diff), "\n", sep = "")

W <- W_simple                                        # the reported weights
stopifnot(all(is.finite(W)))

## --------------------------------------------- 2) best node of a flower ---
best <- integer(150); second <- integer(150)
qe_sum <- 0
for (i in 0:149) {
  x <- Z[i + 1L, ]
  d <- d2_table(W, x)
  b <- which.min(d) - 1L
  d[b + 1L] <- Inf                                  # remove it, then the second best
  best[i + 1L] <- b
  second[i + 1L] <- which.min(d) - 1L
  qe_sum <- qe_sum + sqrt(sum((x - W[b + 1L, ])^2))
}
stopifnot(min(best) >= 0L, max(best) <= 39L)
qe <- qe_sum / 150
## independent (vectorised) check of the best node assignment and of qe
Dm <- matrix(0, nrow = 150L, ncol = NNODES)
for (i in 1:150) {
  x <- Z[i, ]
  for (j in 1:4) { dd <- x[j] - W[, j]; Dm[i, ] <- Dm[i, ] + dd * dd }
}
stopifnot(identical(apply(Dm, 1, which.min) - 1L, best))
stopifnot(abs(qe - sum(sqrt(Dm[cbind(1:150, best + 1L)]) / 150)) < 1e-12)

## --------------------------------------------- 3) topological error -------
non_neighbour <- logical(150)
for (i in 0:149) {
  b <- best[i + 1L]; s <- second[i + 1L]
  dr <- abs(node_row[b + 1L] - node_row[s + 1L])
  dc <- abs(node_col[b + 1L] - node_col[s + 1L])
  non_neighbour[i + 1L] <- !(dr <= 1 && dc <= 1)     # diagonal neighbours count
}
te <- sum(non_neighbour) / 150
## the diagonal has to count: node 0 and node 6 are neighbours
stopifnot(abs(node_row[1L] - node_row[7L]) <= 1 && abs(node_col[1L] - node_col[7L]) <= 1)

## --------------------------------------------- 4) nodes used and purity ---
nodes_used <- length(unique(best))
majority <- character(NNODES)
for (k in 0:(NNODES - 1L)) {
  members <- which(best == k)
  if (length(members) == 0L) { majority[k + 1L] <- ""; next }
  sp <- species[members]
  us <- sort(unique(sp))
  cnt <- tabulate(match(sp, us), nbins = length(us))
  ## alphabetically first species among those with the highest count
  majority[k + 1L] <- us[which.max(cnt)]
}
same <- logical(150)
for (i in 0:149) same[i + 1L] <- species[i + 1L] == majority[best[i + 1L] + 1L]
purity <- sum(same) / 150
stopifnot(purity > 0, purity <= 1)

## ------------------------------------------------------- output files -----
con <- file("weights.csv", "w")
writeLines("node,row,col,w1,w2,w3,w4", con)
for (k in 0:(NNODES - 1L)) {
  writeLines(sprintf("%d,%d,%d,%s,%s,%s,%s", k, node_row[k + 1L], node_col[k + 1L],
                      sprintf("%.15g", W[k + 1L, 1]), sprintf("%.15g", W[k + 1L, 2]),
                      sprintf("%.15g", W[k + 1L, 3]), sprintf("%.15g", W[k + 1L, 4])), con)
}
close(con)

con <- file("nodes.csv", "w")
writeLines("flower,node", con)
for (i in 0:149) writeLines(sprintf("%d,%d", i, best[i + 1L]), con)
close(con)

con <- file("results.json", "w")
writeLines(sprintf('{"qe": %.15g, "te": %.15g, "nodes_used": %d, "purity": %.15g, "max_diff": %.15g}',
                    qe, te, nodes_used, purity, max_diff), con)
close(con)

cat(sprintf("qe = %.12f  te = %.4f (%d of 150)  nodes_used = %d  purity = %.4f (%d of 150)\n",
            qe, te, round(te * 150), nodes_used, purity, round(purity * 150)))
cat("weights.csv, nodes.csv, results.json written\n")