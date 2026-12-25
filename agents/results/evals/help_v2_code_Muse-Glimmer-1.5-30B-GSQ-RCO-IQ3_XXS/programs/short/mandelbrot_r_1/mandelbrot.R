#!/usr/bin/env Rscript
# Mandelbrot set: 2000 x 2000 grid, double precision, max 1000 iterations.
# Memory: row blocks only (never a 2000 x 2000 float/complex array).
# Speed: vectorised active-set iteration, parallel over row blocks (<= 4 cores).
# Symmetry: row i and row 1999-i have y and -y, hence identical escape counts.
# Only the top 1000 rows are computed; the bottom half is the mirror image.

# ---------------------------------------------------------------- simple version
count_simple <- function(x, y) {
  zr <- 0; zi <- 0
  for (n in 1:1000) {
    zr_new <- zr * zr - zi * zi + x
    zi <- 2 * zr * zi + y
    zr <- zr_new
    if (zr * zr + zi * zi > 4) return(n)
  }
  0L
}

compute_simple <- function(nrow, ncol) {
  counts <- matrix(0L, nrow=nrow, ncol=ncol)
  for (i in 0:(nrow - 1)) {
    y <- 1.25 - 2.5 * i / (nrow - 1)
    for (j in 0:(ncol - 1)) {
      x <- -2 + 2.5 * j / (ncol - 1)
      counts[i + 1, j + 1] <- count_simple(x, y)
    }
  }
  counts
}

# ---------------------------------------------------------------- fast version
# Vectorised over all points of a row block; keeps only points not yet escaped.
fast_block <- function(ys, xs) {
  nrow <- length(ys); ncol <- length(xs); n <- nrow * ncol
  counts <- integer(n)                       # row-major order: row 0 first
  zr <- rep(0, n); zi <- rep(0, n)
  cx <- rep(xs, times=nrow)                # row 0, then row 1, ...
  cy <- rep(ys, each=ncol)
  idx <- seq_len(n)
  for (iter in 1:1000) {
    zr2 <- zr * zr; zi2 <- zi * zi
    zi <- 2 * zr * zi + cy
    zr <- zr2 - zi2 + cx
    esc <- (zr * zr + zi * zi) > 4
    if (any(esc)) counts[idx[esc]] <- iter
    keep <- !esc
    if (!any(keep)) break
    idx <- idx[keep]; zr <- zr[keep]; zi <- zi[keep]
    cx <- cx[keep]; cy <- cy[keep]
  }
  matrix(counts, nrow=nrow, ncol=ncol, byrow=TRUE)
}

compute_fast <- function(nrow, ncol) {
  xs <- -2 + 2.5 * (0:(ncol - 1)) / (ncol - 1)
  ys <- 1.25 - 2.5 * (0:(nrow - 1)) / (nrow - 1)
  fast_block(ys, xs)
}

# ---------------------------------------------------------------- order test (3 x 4)
# R matrices are column-major, so rows must be written one by one.
pattern <- matrix(1:12, nrow=3, ncol=4, byrow=TRUE)
tmp <- tempfile(fileext=".bin")
con <- file(tmp, open="wb")
for (r in 1:3) writeBin(as.integer(pattern[r, ]), con, size=2)
close(con)
raw <- readBin(tmp, what="raw", n=24)
# Build expected little-endian bytes explicitly:
exp_bytes <- raw()
for (v in 1:12) { exp_bytes <- c(exp_bytes, as.raw(v %% 256), as.raw(v %/% 256)) }
stopifnot(identical(raw, exp_bytes))
unlink(tmp)
cat("Order test (3 x 4, row-major writeBin): OK\n")

# ---------------------------------------------------------------- small-grid test
simple60 <- compute_simple(60, 60)
fast60 <- compute_fast(60, 60)
stopifnot(identical(simple60, fast60))
cat("Simple vs fast on 60 x 60 grid: identical\n")

# ---------------------------------------------------------------- full grid
xs_full <- -2 + 2.5 * (0:1999) / 1999
block_rows <- 25
block_starts <- seq(0, 999, by=block_rows)          # top half only: rows 0..999
ys_blocks <- lapply(block_starts, function(s) 1.25 - 2.5 * (s + 0:(block_rows - 1)) / 1999)

start_time <- Sys.time()
blocks <- parallel::mclapply(ys_blocks, function(y) fast_block(y, xs_full),
                             mc.cores=4)
seconds <- as.numeric(difftime(Sys.time(), start_time, units="secs"))
stopifnot(length(blocks) == length(block_starts))
stopifnot(all(vapply(blocks, function(m) all(dim(m) == c(block_rows, 2000)), logical(1))))

zeros_top <- sum(sapply(blocks, function(m) sum(m == 0L)))
area <- 2 * zeros_top / 4000000 * 6.25

con <- file("counts.bin", open="wb")
# Top half, row 0 first.
for (m in blocks) for (r in 1:nrow(m)) writeBin(as.integer(m[r, ]), con, size=2)
# Bottom half: mirror of the top half, rows 1999 down to 1000 in output order
# (i.e. last top row first).
for (m in rev(blocks)) for (r in rev(1:nrow(m))) writeBin(as.integer(m[r, ]), con, size=2)
close(con)

cat(sprintf('{"area": %.10f, "seconds": %.6f}\n', area, seconds),
    file="results.json")
cat(sprintf("Full grid: area=%.6f seconds=%.3f zeros_top=%d\n", area, seconds, zeros_top))
