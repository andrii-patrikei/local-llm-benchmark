iris2 <- read.csv("iris.csv")
X <- as.matrix(iris2[, 1:4])
X <- sweep(X, 2, colMeans(X))
X <- sweep(X, 2, sqrt(colMeans(X^2)), "/")                  # divides by n
start <- read.csv("start.csv")$flower + 1
order <- read.csv("order.csv")$flower + 1
row <- (0:39) %/% 5
col <- (0:39) %% 5
steps <- 10000

simple <- function() {
  W <- X[start, ]
  for (t in 0:(steps - 1)) {
    x <- X[order[t + 1], ]
    best <- 1
    least <- Inf
    for (k in 1:40) {
      d <- 0
      for (j in 1:4) d <- d + (x[j] - W[k, j])^2
      if (d < least) { least <- d; best <- k }
    }
    a <- 0.5 * (0.01 / 0.5)^(t / (steps - 1))
    s <- 3 * (0.5 / 3)^(t / (steps - 1))
    for (k in 1:40) {
      h <- a * exp(-((row[k] - row[best])^2 + (col[k] - col[best])^2) / (2 * s^2))
      for (j in 1:4) W[k, j] <- W[k, j] + h * (x[j] - W[k, j])
    }
  }
  W
}

fast <- function() {
  W <- X[start, ]
  D2 <- outer(row, row, "-")^2 + outer(col, col, "-")^2
  for (t in 0:(steps - 1)) {
    d <- matrix(X[order[t + 1], ], 40, 4, byrow = TRUE) - W
    b <- which.min(rowSums(d^2))
    a <- 0.5 * (0.01 / 0.5)^(t / (steps - 1))
    s <- 3 * (0.5 / 3)^(t / (steps - 1))
    W <- W + a * exp(-D2[, b] / (2 * s^2)) * d
  }
  W
}

W <- unname(fast())
max_diff <- max(abs(W - unname(simple())))
D <- sapply(1:40, function(k) sqrt(rowSums(sweep(X, 2, W[k, ])^2)))
b <- max.col(-D, "first")
second <- apply(D, 1, function(d) order(d)[2])
order <- NULL
te <- mean(abs(row[b] - row[second]) > 1 | abs(col[b] - col[second]) > 1)
purity <- sum(apply(table(b, iris2$Species), 1, max)) / 150
num <- function(v) formatC(v, digits = 15, format = "g")
writeLines(c("node,row,col,w1,w2,w3,w4", paste(0:39, row, col, num(W[, 1]), num(W[, 2]), num(W[, 3]), num(W[, 4]), sep = ",")), "weights.csv")
writeLines(c("flower,node", paste(0:149, b - 1, sep = ",")), "nodes.csv")
writeLines(sprintf('{"qe": %.12g, "te": %.12g, "nodes_used": %d, "purity": %.12g, "max_diff": %.3g}',
                   mean(D[cbind(1:150, b)]), te, length(unique(b)), purity, max_diff), "results.json")
