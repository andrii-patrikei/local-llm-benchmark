#!/usr/bin/env Rscript
# Mandelbrot escape counts in double precision.
# Row i (0-based) is the top first: y = 1.25 - 2.5*i/(nrow-1)
# Column j (0-based): x = -2 + 2.5*j/(ncol-1)
# Count = first step n (1..maxiter) with |z| > 2, starting z=0,
# z = z^2 + c; 0 if never escapes within maxiter.

# ---- Simple version: plain scalar loops ----
compute_simple <- function(nrow, ncol, maxiter = 1000L) {
  counts <- matrix(0L, nrow = nrow, ncol = ncol)
  for (i in 0:(nrow - 1L)) {
    y <- 1.25 - 2.5 * i / (nrow - 1L)
    for (j in 0:(ncol - 1L)) {
      x <- -2 + 2.5 * j / (ncol - 1L)
      zr <- 0.0
      zi <- 0.0
      cnt <- 0L
      for (n in seq_len(maxiter)) {
        zr_new <- zr * zr - zi * zi + x
        zi_new <- 2.0 * zr * zi + y
        zr <- zr_new
        zi <- zi_new
        if (zr * zr + zi * zi > 4.0) {
          cnt <- n
          break
        }
      }
      counts[i + 1L, j + 1L] <- cnt
    }
  }
  counts
}

# ---- Fast version: vectorised over a block of rows ----
# Returns a flat integer vector in row-major order:
# element (i_local* ncols + j) + 1 for row i_local, column j (0-based).
compute_block_fast <- function(i_start, i_end, ncols, maxiter = 1000L) {
  # i_start, i_end: 0-based inclusive row indices
  nrows <- i_end - i_start + 1L
  xs <- -2 + 2.5 * seq(0, ncols - 1L) / (ncols - 1L)
  ys <- 1.25 - 2.5 * (i_start + seq(0, nrows - 1L)) / 1999
  # Row-major: first row all columns, then next row, ...
  cx <- rep(xs, times = nrows)
  cy <- rep(ys, each = ncols)
  n <- nrows * ncols
  xr <- numeric(n)
  yr <- numeric(n)
  counts <- integer(n)
  idx <- seq_len(n)  # still-active points (row-major indices)
  for (n_iter in seq_len(maxiter)) {
    x <- xr[idx]
    y <- yr[idx]
    xn <- x * x - y * y + cx[idx]
    yn <- 2.0 * x * y + cy[idx]
    xr[idx] <- xn
    yr[idx] <- yn
    escaped <- xn * xn + yn * yn > 4.0
    if (any(escaped)) {
      counts[idx[escaped]] <- n_iter
      idx <- idx[!escaped]
    }
    if (length(idx) == 0L) break
  }
  counts
}

# Fast version returning a matrix (for the small-grid test only).
compute_fast_matrix <- function(nrow, ncol, maxiter = 1000L) {
  # Use the generic block routine with the region scaled to this grid
  # by temporarily using a helper that recomputes xs/ys for nrow/ncol.
  # Simpler: inline the same active-set algorithm here.
  xs <- -2 + 2.5 * seq(0, ncol - 1L) / (ncol - 1L)
  ys <- 1.25 - 2.5 * seq(0, nrow - 1L) / (nrow - 1L)
  cx <- rep(xs, times = nrow)
  cy <- rep(ys, each = ncol)
  n <- nrow * ncol
  xr <- numeric(n)
  yr <- numeric(n)
  counts <- integer(n)
  idx <- seq_len(n)
  for (n_iter in seq_len(maxiter)) {
    x <- xr[idx]
    y <- yr[idx]
    xn <- x * x - y * y + cx[idx]
    yn <- 2.0 * x * y + cy[idx]
    xr[idx] <- xn
    yr[idx] <- yn
    escaped <- xn * xn + yn * yn > 4.0
    if (any(escaped)) {
      counts[idx[escaped]] <- n_iter
      idx <- idx[!escaped]
    }
    if (length(idx) == 0L) break
  }
  matrix(counts, nrow = nrow, ncol = ncol, byrow = TRUE)
}

# ---- Tests ----
# 1) Row/column order test (3 x 4): writeBin writes a flat vector in
#    the order given. A matrix is stored column-by-column in R, so a
#    matrix must NOT be written directly for row-major output.
#    Here we write the flat row-major vector 1..12 and verify the bytes.
test_order <- function() {
  v <- as.integer(1:12)  # row 0: 1 2 3 4 ; row 1: 5 6 7 8 ; row 2: 9 10 11 12
  con <- file("order_test.bin", open = "wb")
  writeBin(v, con, size = 2L)
  close(con)
  raw <- readBin("order_test.bin", what = "raw", n = 24L)
  # Decode little-endian uint16 explicitly:
  ints <- integer(12)
  for (k in seq_len(12)) {
    ints[k] <- as.integer(raw[2 * k - 1L]) + 256L * as.integer(raw[2 * k])
  }
  unlink("order_test.bin")
  stopifnot(identical(ints, as.integer(1:12)))
  cat("order test (3x4 row-major): OK\n")
}

test_order()

# 2) Simple vs fast on 60 x 60.
t_small <- system.time({
  simple <- compute_simple(60L, 60L, 1000L)
  fast <- compute_fast_matrix(60L, 60L, 1000L)
})
stopifnot(identical(simple, fast))
cat(sprintf("small grid 60x60 simple == fast: OK (%.1f s)\n", t_small[3]))

# ---- Full grid, blockwise with up to 4 threads ----
NROW <- 2000L
NCOL <- 2000L
MAXITER <- 1000L
BLOCK <- 250L  # rows per block; 8 blocks, processed 4 at a time

has_parallel <- requireNamespace("parallel", quietly = TRUE)
n_cores <- if (has_parallel) min(4L, parallel::detectCores()) else 1L
cat(sprintf("using %d core(s)\n", n_cores))

block_starts <- seq(0L, NROW - 1L, by = BLOCK)
block_ends <- pmin(block_starts + BLOCK - 1L, NROW - 1L)

start_time <- Sys.time()
con <- file("counts.bin", open = "wb")
total_zero <- 0L
# Process at most 4 blocks per parallel batch, so at most
# 4*250*2000 integer counts are held at once (no 2000x2000
# floating-point / complex array is ever created).
for (batch_start in seq_along(block_starts)[seq(1L, length(block_starts), by = 4L)]) {
  batch_idx <- batch_start:min(batch_start + 3L, length(block_starts))
  args <- lapply(batch_idx, function(k) list(block_starts[k], block_ends[k], NCOL, MAXITER))
  if (n_cores > 1L) {
    results <- parallel::mclapply(args, function(a) {
      compute_block_fast(a[[1]], a[[2]], a[[3]], a[[4]])
    }, mc.cores = n_cores, mc.preschedule = TRUE)
  } else {
    results <- lapply(args, function(a) {
      compute_block_fast(a[[1]], a[[2]], a[[3]], a[[4]])
    })
  }
  for (res in results) {
    total_zero <- total_zero + sum(res == 0L)
    writeBin(res, con, size = 2L)  # flat row-major, uint16 LE
  }
  rm(results); gc()
}
close(con)
seconds <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
area <- total_zero / (NROW * NCOL) * 6.25
cat(sprintf("area=%.6f seconds=%.3f zero=%d\n", area, seconds, total_zero))

json <- sprintf('{"area": %.6f, "seconds": %.3f}', area, seconds)
writeLines(json, "results.json")
