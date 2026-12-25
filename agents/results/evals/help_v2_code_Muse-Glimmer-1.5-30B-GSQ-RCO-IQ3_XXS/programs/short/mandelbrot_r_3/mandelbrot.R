# Mandelbrot set: simple (plain loops) + fast (vectorised, active-set,
# parallel row blocks). Double precision. No packages beyond base/parallel.
# Region: x = -2 + 2.5*j/(ncol-1), y = 1.25 - 2.5*i/(nrow-1).
# Count: first n in 1..1000 with |z| > 2 after z = z^2 + c, else 0.

MAXITER <- 1000L

# ---- simple version: plain loops ------------------------------------------
count_point_simple <- function(x, y, maxiter = MAXITER) {
  zr <- 0.0
  zi <- 0.0
  for (n in seq_len(maxiter)) {
    # z = z^2 + c
    new_zr <- zr * zr - zi * zi + x
    new_zi <- 2.0 * zr * zi + y
    zr <- new_zr
    zi <- new_zi
    if (zr * zr + zi * zi > 4.0) return(as.integer(n))
  }
  return(0L)
}

simple_grid <- function(nrow, ncol) {
  out <- matrix(0L, nrow = nrow, ncol = ncol)
  for (i in 0:(nrow - 1)) {
    y <- 1.25 - 2.5 * i / (nrow - 1)
    for (j in 0:(ncol - 1)) {
      x <- -2.0 + 2.5 * j / (ncol - 1)
      out[i + 1, j + 1] <- count_point_simple(x, y)
    }
  }
  out
}

# ---- fast version: vectorised, keeping only not-yet-escaped points --------
# Rows i0..i1-1 (0-based, i1 exclusive) of a grid with nrow x ncol points.
# Returns an integer matrix (i1-i0) x ncol, in row-major logical order.
fast_block <- function(i0, i1, nrow, ncol, maxiter = MAXITER) {
  nrows <- i1 - i0
  # Build xr / yi in row-major order (row 0 first), using rep for speed.
  xr <- rep(-2.0 + 2.5 * (0:(ncol - 1)) / (ncol - 1), times = nrows)
  yi <- rep(1.25 - 2.5 * (i0:(i1 - 1)) / (nrow - 1), each = ncol)
  N <- nrows * ncol
  zr <- numeric(N)
  zi <- numeric(N)
  counts <- integer(N)          # row-major vector; 0 = in set / not yet escaped
  idx <- seq_len(N)             # positions of still-active points
  for (n in seq_len(maxiter)) {
    if (length(idx) == 0L) break
    new_zr <- zr * zr - zi * zi + xr
    new_zi <- 2.0 * zr * zi + yi
    esc <- (new_zr * new_zr + new_zi * new_zi) > 4.0
    if (any(esc)) {
      counts[idx[esc]] <- n
      keep <- !esc
      zr <- new_zr[keep]
      zi <- new_zi[keep]
      xr <- xr[keep]
      yi <- yi[keep]
      idx <- idx[keep]
    } else {
      zr <- new_zr
      zi <- new_zi
    }
  }
  matrix(counts, nrow = nrows, ncol = ncol, byrow = TRUE)
}

fast_grid <- function(nrow, ncol, maxiter = MAXITER) {
  fast_block(0L, nrow, nrow, ncol, maxiter)
}

# ---- tests -----------------------------------------------------------------
# 1) Row/column order test on a 3 x 4 pattern (R stores column-by-column,
#    so flatten row-by-row explicitly via t() before writeBin).
pattern <- matrix(1:12, nrow = 3, ncol = 4, byrow = TRUE)
con <- file("order_test.bin", open = "wb")
writeBin(as.vector(t(pattern)), con, size = 2L)
close(con)
got <- readBin("order_test.bin", what = "integer", n = 12, size = 2L)
stopifnot(identical(as.integer(got), as.integer(1:12)))
unlink("order_test.bin")
cat("order test (3x4): OK\n")

# 2) Simple vs fast on a small 60 x 60 grid of the same region.
t0 <- Sys.time()
simple_small <- simple_grid(60L, 60L)
fast_small <- fast_grid(60L, 60L)
stopifnot(identical(simple_small, fast_small))
cat(sprintf("60x60 simple vs fast: identical (%s)\n",
            format(Sys.time() - t0)))

# ---- full grid, in row blocks, parallel ------------------------------------
NROW <- 2000L
NCOL <- 2000L
BLOCK <- 50L                      # 40 blocks; each block ~100k points
starts <- seq(0L, NROW - 1L, by = BLOCK)

t_start <- Sys.time()
blocks <- parallel::mclapply(starts, function(i0) {
  fast_block(i0, min(i0 + BLOCK, NROW), NROW, NCOL)
}, mc.cores = 4L, mc.preschedule = TRUE)
t_seconds <- as.numeric(difftime(Sys.time(), t_start, units = "secs"))

# Write counts.bin row after row (row 0 first), uint16 little-endian.
# Each block is a matrix; as.vector(t(block)) is row-major order.
zero_count <- 0L
con <- file("counts.bin", open = "wb")
for (blk in blocks) {
  zero_count <- zero_count + sum(blk == 0L)
  writeBin(as.vector(t(blk)), con, size = 2L)
}
close(con)
rm(blocks)

area <- zero_count / (NROW * NCOL) * 6.25
cat(sprintf("area=%.6f seconds=%.3f zero=%d\n", area, t_seconds, zero_count))
writeLines(sprintf('{"area": %.6f, "seconds": %.3f}', area, t_seconds),
           "results.json")
