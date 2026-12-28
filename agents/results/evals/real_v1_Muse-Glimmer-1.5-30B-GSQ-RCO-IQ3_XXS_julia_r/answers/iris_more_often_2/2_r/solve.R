#!/usr/bin/env Rscript

# LCG: x = (1103515245*x + 12345) mod 2^31, u = x / 2^31
# Product exceeds 2^53, so do modular multiplication with 16-bit splits
# (exact in double precision). Terms with factor 2^32 vanish mod 2^31.
MOD <- 2147483648  # 2^31

next_u <- function(x) {
  a_hi <- 16838          # floor(1103515245 / 65536)
  a_lo <- 1103515245 - a_hi * 65536
  x_hi <- floor(x / 65536)
  x_lo <- x - x_hi * 65536
  # a*x mod 2^31 = a_hi*x_lo*65536 + a_lo*x_hi*65536 + a_lo*x_lo (mod 2^31)
  v <- a_hi * x_lo * 65536 + a_lo * x_hi * 65536 + a_lo * x_lo + 12345
  x_new <- v %% MOD
  list(x = x_new, u = x_new / MOD)
}

# Sanity check for the RNG (seed 1, first value)
stopifnot(abs(next_u(1)$x - 1103527590) < 1e-6)

df <- read.csv("iris.csv", stringsAsFactors = FALSE)
Xraw <- as.matrix(df[, 1:4])
species <- df$Species
n <- nrow(Xraw)

# Scale each measurement: subtract mean, divide by sd (n-1)
means <- colMeans(Xraw)
sds <- apply(Xraw, 2, sd)  # R sd uses n-1
X <- sweep(sweep(Xraw, 2, means, "-"), 2, sds, "/")
low <- apply(X, 2, min)
high <- apply(X, 2, max)

species_levels <- c("setosa", "versicolor", "virginica")
sp_idx <- match(species, species_levels)  # 1,2,3

# List A: 150 in file order. List B: 150 + 50 setosa (file order) x3 = 300
listA <- 1:n
setosa_idx <- which(species == "setosa")
listB <- c(listA, rep(setosa_idx, times = 3))

# Grid: 8 rows x 5 cols, node i = 5*row + col (0-based)
n_nodes <- 40
node_row <- rep(0:7, each = 5)
node_col <- rep(0:4, times = 8)
# Precompute grid distances between all pairs of nodes
dgrid <- matrix(0, n_nodes, n_nodes)
for (i in 1:n_nodes) {
  dgrid[i, ] <- sqrt((node_row - node_row[i])^2 + (node_col - node_col[i])^2)
}
dgrid2 <- dgrid^2

run_map <- function(seed, lst) {
  x <- seed
  # Initialization: node 0..39, measurement 1..4
  W <- matrix(0, n_nodes, 4)
  for (i in 1:n_nodes) {
    for (j in 1:4) {
      nxt <- next_u(x); x <- nxt$x
      W[i, j] <- low[j] + nxt$u * (high[j] - low[j])
    }
  }
  L <- length(lst)
  for (t in 0:9999) {
    nxt <- next_u(x); x <- nxt$x
    idx <- lst[floor(nxt$u * L) + 1]  # 0-based place -> R index
    flower <- X[idx, ]
    diff <- W - matrix(flower, n_nodes, 4, byrow = TRUE)
    d2 <- rowSums(diff^2)
    winner <- which.min(d2)  # first = smallest node number on tie
    a <- 0.5 - 0.49 * t / 9999
    s <- 3 - 2.5 * t / 9999
    h <- exp(-dgrid2[, winner] / (2 * s^2))
    factor <- a * h
    W <- W + (matrix(flower, n_nodes, 4, byrow = TRUE) - W) * factor
  }
  # Evaluation on finished map: each of the 150 flowers once
  counts <- matrix(0, n_nodes, 3)
  qe_sum <- 0
  for (k in 1:n) {
    flower <- X[k, ]
    diff <- W - matrix(flower, n_nodes, 4, byrow = TRUE)
    d2 <- rowSums(diff^2)
    winner <- which.min(d2)
    qe_sum <- qe_sum + sqrt(d2[winner])
    counts[winner, sp_idx[k]] <- counts[winner, sp_idx[k]] + 1
  }
  # Node belongs to a species if it strictly exceeds each other species
  setosa_nodes <- 0
  others_nodes <- 0
  for (i in 1:n_nodes) {
    if (all(counts[i, ] > 0) || any(counts[i, ] > 0)) {
      # find strictly largest
      mx <- max(counts[i, ])
      if (sum(counts[i, ] == mx) == 1) {
        if (which.max(counts[i, ]) == 1) setosa_nodes <- setosa_nodes + 1
        else others_nodes <- others_nodes + 1
      }
    }
  }
  list(setosa = setosa_nodes, others = others_nodes, qe = qe_sum / n)
}

resA <- list()
resB <- list()
for (seed in 1:20) {
  ra <- run_map(seed, listA)
  rb <- run_map(seed, listB)
  resA[[seed]] <- ra
  resB[[seed]] <- rb
  cat(sprintf("seed %d: A setosa=%d others=%d qe=%.6f | B setosa=%d others=%d qe=%.6f\n",
              seed, ra$setosa, ra$others, ra$qe, rb$setosa, rb$others, rb$qe))
}

out <- list(
  setosa_nodes_a = sum(vapply(resA, function(r) r$setosa, numeric(1))),
  setosa_nodes_b = sum(vapply(resB, function(r) r$setosa, numeric(1))),
  others_nodes_a = sum(vapply(resA, function(r) r$others, numeric(1))),
  others_nodes_b = sum(vapply(resB, function(r) r$others, numeric(1))),
  quantization_error_a = mean(vapply(resA, function(r) r$qe, numeric(1))),
  quantization_error_b = mean(vapply(resB, function(r) r$qe, numeric(1))),
  maps_with_more = sum(vapply(1:20, function(i) resB[[i]]$setosa > resA[[i]]$setosa, logical(1)))
)

# Write JSON without rounding: use jsonlite if available, else manual
if (requireNamespace("jsonlite", quietly = TRUE)) {
  jsonlite::write_json(out, "results.json", auto_unbox = TRUE, digits = 15)
} else {
  txt <- paste0("{", paste(sprintf('"%s": %s', names(out),
    vapply(out, function(v) format(v, digits = 15, scientific = FALSE), character(1))),
    collapse = ", "), "}")
  writeLines(txt, "results.json")
}
print(out)
