#!/usr/bin/env Rscript
# Mandelbrot set, double precision.
# Simple version (plain loops) tested on 60x60, then fast vectorised/blocked version.
# Full grid: 2000 x 2000, row 0 top (y = 1.25).
# Count: first n in 1..1000 with |z| > 2 after z = z^2 + c, starting z = 0.
# 0 if none within 1000 steps.

MAXITER <- 1000L

# --- Simple version ---------------------------------------------------------
simple_grid <- function(nrow, ncol) {
  counts <- matrix(0L, nrow = nrow, ncol = ncol)
  for (i in 0:(nrow - 1)) {
    y <- 1.25 - 2.5 * i / (nrow - 1)  # note: for general test grid use same formula
    # For the 60x60 test this matches the spec formula with 60 in place of 2000
    # only if denominator is (nrow-1); the spec for full grid uses 1999.
    # The test below uses the same helper for both, so they are comparable.
    for (j in 0:(ncol - 1)) {
      x <- -2 + 2.5 * j / (ncol - 1)
      zr <- 0.0; zi <- 0.0
      cnt <- 0L
      for (n in 1:MAXITER) {
        zr_new <- zr * zr - zi * zi + x
        zi_new <- 2.0 * zr * zi + y
        zr <- zr_new; zi <- zi_new
        if (zr * zr + zi * zi > 4.0) { cnt <- n; break }
      }
      counts[i + 1, j + 1] <- cnt
    }
  }
  counts
}

# --- Fast version for one block of rows ------------------------------------
# rows: integer vector of row indices (0-based), ncol: number of columns.
# Returns a vector of counts in row-major order (row by row), length length(rows)*ncol.
# Only the active (not yet escaped) points are kept; vectors shrink as points escape.
fast_block <- function(rows, ncol) {
  # Build initial active vectors in row-major order.
  # x repeated for each row, y constant within a row.
  xs <- -2 + 2.5 * (0:(ncol - 1)) / (ncol - 1)
  # For a block, y per row:
  ys_row <- 1.25 - 2.5 * rows / (ncol - 1)  # ncol-1 == 1999 for full grid; for tests ncol==nrow so same
  # Actually denominator for y should be (nrow_total-1). We pass it via global? 
  # To keep this function self-contained, caller sets .y_denom.
  ys_row <- 1.25 - 2.5 * rows / .y_denom
  n <- length(rows) * ncol
  xr <- rep(xs, times = length(rows))
  yr <- rep(ys_row, each = ncol)
  zr <- rep(0.0, n)
  zi <- rep(0.0, n)
  idx <- seq_len(n)          # position in row-major block vector
  counts <- integer(n)
  for (k in seq_len(MAXITER)) {
    zr_new <- zr * zr - zi * zi + xr
    zi_new <- 2.0 * zr * zi + yr
    escaped <- (zr_new * zr_new + zi_new * zi_new) > 4.0
    if (any(escaped)) {
      counts[idx[escaped]] <- k
    }
    keep <- !escaped
    if (!any(keep)) break
    zr <- zr_new[keep]; zi <- zi_new[keep]
    xr <- xr[keep]; yr <- yr[keep]
    idx <- idx[keep]
    if (length(idx) == 0L) break
  }
  counts
}

# Fast grid (single-threaded version, used for the small test; blocks internally)
fast_grid <- function(nrow, ncol, block_rows = 20L) {
  .y_denom <<- (nrow - 1)
  blocks <- split(0:(nrow - 1), ceiling((0:(nrow - 1) + 1) / block_rows))
  vec_all <- integer(nrow * ncol)
  pos <- 1L
  for (blk in blocks) {
    cvec <- fast_block(blk, ncol)
    vec_all[pos:(pos + length(cvec) - 1)] <- cvec
    pos <- pos + length(cvec)
  }
  # vec_all is row-major; matrix() fills column-major, so transpose first:
  out <- matrix(vec_all, nrow = nrow, ncol = ncol, byrow = TRUE)
  out
}

# Test order of rows/columns on a 3x4 pattern (matrix column-major check)
test_order <- function() {
  m <- matrix(1:12, nrow = 3, ncol = 4)  # column-major: first column 1,2,3
  # Row-major sequence should be: 1,4,7,10,2,5,8,11,3,6,9,12
  stopifnot(all.equal(as.vector(t(m)), c(1,4,7,10,2,5,8,11,3,6,9,12)))
  cat("order test OK\n")
}

# --- Tests on 60x60 ---------------------------------------------------------
test_order()

.y_denom <- 59
simple <- simple_grid(60, 60)
fast <- fast_grid(60, 60, block_rows = 20L)
stopifnot(identical(simple, fast))
cat("60x60 simple == fast OK\n")

# --- Full grid, blocked and parallel ---------------------------------------
NROW <- 2000L; NCOL <- 2000L; BLOCK_ROWS <- 100L
.y_denom <- 1999

block_list <- lapply(seq(0, NROW - 1, by = BLOCK_ROWS), function(s) {
  seq(s, min(s + BLOCK_ROWS - 1, NROW - 1))
})

compute_block <- function(blk) {
  cvec <- fast_block(blk, NCOL)
  list(counts = cvec, nzero = sum(cvec == 0L))
}

ncores <- min(4L, parallel::detectCores())
start <- Sys.time()
if (ncores > 1L) {
  results <- parallel::mclapply(block_list, compute_block, mc.cores = ncores)
} else {
  results <- lapply(block_list, compute_block)
}
elapsed <- as.numeric(difftime(Sys.time(), start, units = "secs"))

# Write counts.bin block by block (row-major, unsigned 16-bit little endian).
# writeBin writes integers in little-endian? R's writeBin uses ... check: it writes
# in the machine's order? Actually writeBin for raw? Safer: use writeBin with size=2
# on integer vector; on little-endian machines (x86) this is little-endian.
# Verify byte order below with a known value.
con <- file("counts.bin", "wb")
for (res in results) {
  writeBin(as.integer(res$counts), con, size = 2L)
}
close(con)

total <- NROW * NCOL
nzero <- sum(vapply(results, function(r) r$nzero, numeric(1)))
area <- (nzero / total) * 6.25

# Verify file size and byte order
stopifnot(file.size("counts.bin") == 8000000)
# First point: c = -2 + 1.25i ; |c|>2 so count should be 1. Check first bytes.
raw <- readBin("counts.bin", what = "raw", n = 2)
# little-endian uint16 value 1 => bytes 01 00
stopifnot(raw[1] == as.raw(1) && raw[2] == as.raw(0))

json <- sprintf('{"area": %.10f, "seconds": %.6f}', area, elapsed)
cat(json, "\n")
writeLines(json, "results.json")
cat(sprintf("area=%.6f seconds=%.2f nzero=%d\n", area, elapsed, nzero))
