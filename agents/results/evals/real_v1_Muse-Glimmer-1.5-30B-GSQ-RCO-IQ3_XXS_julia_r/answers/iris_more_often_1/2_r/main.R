df <- read.csv("iris.csv", check.names=FALSE)
Xraw <- as.matrix(df[, 1:4])
storage.mode(Xraw) <- "numeric"
species <- as.character(df[, 5])
n <- nrow(Xraw) # 150
means <- colMeans(Xraw)
sds <- apply(Xraw, 2, sd) # n-1
X <- sweep(sweep(Xraw, 2, means, "-"), 2, sds, "/")
lows <- apply(X, 2, min)
highs <- apply(X, 2, max)

# RNG state as double integer < 2^31, exact via 16-bit split
next_u <- function(x) {
  # compute (1103515245*x + 12345) mod 2^31
  a1 <- 1103515245 %% 65536
  a2 <- floor(1103515245 / 65536)
  x1 <- x %% 65536
  x2 <- floor(x / 65536)
  term1 <- a1 * x1
  term2 <- (a1 * x2 + a2 * x1) * 65536
  # a2*x2*2^32 vanishes mod 2^31
  val <- (term1 + term2 + 12345) %% 2147483648
  list(x = val, u = val / 2147483648)
}

# grid coords for 40 nodes
rows <- rep(0:7, each = 5) # i=5*row+col : row=floor(i/5)
# rep(0:7, each=5) gives 0,0,0,0,0,1,... correct
cols <- rep(0:4, times = 8)

run_map <- function(seed, listB) {
  x <- as.numeric(seed)
  # init 40 nodes x 4
  W <- matrix(0, nrow = 40, ncol = 4)
  for (i in 1:40) {
    for (j in 1:4) {
      r <- next_u(x); x <- r$x
      W[i, j] <- lows[j] + r$u * (highs[j] - lows[j])
    }
  }
  # build list indices (1-based positions in X)
  idx <- 1:150
  if (listB) {
    setosa_idx <- which(species == "setosa")
    idx <- c(idx, rep(setosa_idx, times = 3))
  }
  L <- length(idx)
  for (t in 0:9999) {
    r <- next_u(x); x <- r$x
    pos <- floor(r$u * L) # 0-based
    flower <- X[idx[pos + 1], ]
    # distances to all nodes
    diff <- sweep(W, 2, flower, "-")
    dist <- sqrt(rowSums(diff^2))
    winner <- which.min(dist) # first minimum = smaller node number (1-based)
    a <- 0.5 - 0.49 * t / 9999
    s <- 3 - 2.5 * t / 9999
    d2 <- (rows - rows[winner])^2 + (cols - cols[winner])^2
    h <- exp(-d2 / (2 * s^2))
    W <- W + (a * h) * sweep(W, 2, flower, "-") * -1 # careful: W + a*h*(flower-W)
    # Above expression: sweep(W,2,flower,"-") is W-flower, times -1 = flower-W. OK but rewrite clearly below? Keep as is.
  }
  # evaluation on 150 flowers once
  counts <- matrix(0, nrow = 40, ncol = 3) # setosa, versicolor, virginica
  qe_sum <- 0
  for (k in 1:150) {
    flower <- X[k, ]
    diff <- sweep(W, 2, flower, "-")
    dist <- sqrt(rowSums(diff^2))
    winner <- which.min(dist)
    qe_sum <- qe_sum + dist[winner]
    sp <- species[k]
    if (sp == "setosa") counts[winner, 1] <- counts[winner, 1] + 1
    else if (sp == "versicolor") counts[winner, 2] <- counts[winner, 2] + 1
    else if (sp == "virginica") counts[winner, 3] <- counts[winner, 3] + 1
    else stop(paste("unknown species", sp))
  }
  setosa_nodes <- 0
  others_nodes <- 0
  for (i in 1:40) {
    if (all(counts[i, ] == 0)) next
    mx <- max(counts[i, ])
    if (sum(counts[i, ] == mx) != 1) next # tie
    if (which.max(counts[i, ]) == 1) setosa_nodes <- setosa_nodes + 1 else others_nodes <- others_nodes + 1
  }
  list(setosa = setosa_nodes, others = others_nodes, qe = qe_sum / 150)
}

# test RNG known sequence for seed 1: first x should be 1103515245+12345=1103527590
stopifnot(next_u(1)$x == 1103527590)

setosa_a <- 0; setosa_b <- 0; others_a <- 0; others_b <- 0
qe_a_sum <- 0; qe_b_sum <- 0; maps_with_more <- 0
for (seed in 1:20) {
  ra <- run_map(seed, FALSE)
  rb <- run_map(seed, TRUE)
  setosa_a <- setosa_a + ra$setosa
  setosa_b <- setosa_b + rb$setosa
  others_a <- others_a + ra$others
  others_b <- others_b + rb$others
  qe_a_sum <- qe_a_sum + ra$qe
  qe_b_sum <- qe_b_sum + rb$qe
  if (rb$setosa > ra$setosa) maps_with_more <- maps_with_more + 1
  cat(seed, ra$setosa, rb$setosa, ra$others, rb$others, ra$qe, rb$qe, "\n")
}
res <- list(
  setosa_nodes_a = setosa_a,
  setosa_nodes_b = setosa_b,
  others_nodes_a = others_a,
  others_nodes_b = others_b,
  quantization_error_a = qe_a_sum / 20,
  quantization_error_b = qe_b_sum / 20,
  maps_with_more = maps_with_more
)
# write JSON with full precision
fmt_num <- function(v) {
  if (is.integer(v) || (is.numeric(v) && v == floor(v) && abs(v) < 1e15)) {
    sprintf("%d", as.integer(v))
  } else {
    sprintf("%.17g", v)
  }
}
lines <- sapply(names(res), function(nm) paste0('  "', nm, '": ', fmt_num(res[[nm]])))
txt <- paste0("{\n", paste(lines, collapse=",\n"), "\n}\n")
writeLines(txt, "results.json")
cat(txt)
