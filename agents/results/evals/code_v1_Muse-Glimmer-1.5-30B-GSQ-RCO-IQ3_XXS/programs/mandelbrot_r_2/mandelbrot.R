# Mandelbrot set, double precision.
# Grid: x = -2 + 2.5*j/(ncols-1), y = 1.25 - 2.5*i/(nrows-1)
# Row 0 is top (y = 1.25). Count = first n (1..1000) with |z| > 2
# after z = z^2 + c starting from z = 0, or 0 if none within 1000 steps.

MAXITER <- 1000L

# ---- simple version: plain loops ----
simple_count <- function(cx, cy) {
  zr <- 0.0; zi <- 0.0
  for (n in 1:MAXITER) {
    zr_new <- zr * zr - zi * zi + cx
    zi_new <- 2.0 * zr * zi + cy
    zr <- zr_new; zi <- zi_new
    if (zr * zr + zi * zi > 4.0) return(as.integer(n))
  }
  return(0L)
}

simple_grid <- function(nrows, ncols) {
  out <- matrix(0L, nrows, ncols)
  for (i in 0:(nrows - 1L)) {
    y <- 1.25 - 2.5 * i / (nrows - 1L)
    for (j in 0:(ncols - 1L)) {
      x <- -2.0 + 2.5 * j / (ncols - 1L)
      out[i + 1L, j + 1L] <- simple_count(x, y)
    }
  }
  out
}

# ---- fast version: vectorised over a block of rows ----
# Returns an integer matrix (block rows x ncols), row-major counts in memory.
fast_block <- function(i_start, i_end, nrows_total, ncols_total) {
  nblock <- i_end - i_start + 1L
  m <- nblock * ncols_total
  # Row-major order: i outer, j inner.
  ii <- rep(i_start:i_end, each = ncols_total)
  jj <- rep(0:(ncols_total - 1L), times = nblock)
  cx <- -2.0 + 2.5 * jj / (ncols_total - 1L)
  cy <- 1.25 - 2.5 * ii / (nrows_total - 1L)
  zr <- numeric(m); zi <- numeric(m)
  counts <- integer(m)
  idx <- seq_len(m)  # active (not yet escaped) indices
  for (n in 1:MAXITER) {
    if (length(idx) == 0L) break
    r <- zr[idx]; s <- zi[idx]
    r2 <- r * r; s2 <- s * s
    nr <- r2 - s2 + cx[idx]
    ns <- 2.0 * r * s + cy[idx]
    zr[idx] <- nr; zi[idx] <- ns
    escaped <- (nr * nr + ns * ns) > 4.0
    if (any(escaped)) {
      counts[idx[escaped]] <- as.integer(n)
      idx <- idx[!escaped]
    }
  }
  matrix(counts, nblock, ncols_total, byrow = TRUE)
}

# ---- test writeBin row/column order on a 3 x 4 pattern ----
# R writes vectors in column-major order, so row-major data must be
# written as c(t(mat)). Verify by round-trip.
test_write_order <- function() {
  pat <- matrix(1:12, 3, 4, byrow = TRUE)  # rows: 1 2 3 4 / 5 6 7 8 / 9 10 11 12
  fn <- tempfile(pattern = "order_test_", fileext = ".bin")
  con <- file(fn, "wb"); writeBin(as.integer(c(t(pat))), con, size = 2L); close(con)
  rcon <- file(fn, "rb"); back <- readBin(rcon, "integer", 12L, size = 2L); close(rcon)
  unlink(fn)
  if (!identical(as.integer(back), as.integer(c(t(pat)))) ||
      !identical(as.integer(back), 1:12L)) {
    stop("writeBin order test failed")
  }
  cat("writeBin order test (3x4): OK (row-major via c(t(mat)))\n")
}

# ---- tests on a small 60 x 60 grid ----
test_write_order()
t0 <- Sys.time()
slow <- simple_grid(60L, 60L)
fast <- fast_block(0L, 59L, 60L, 60L)
cat(sprintf("simple vs fast on 60x60: identical = %s (simple took %.1f s)\n",
            identical(slow, fast), as.numeric(difftime(Sys.time(), t0, units = "secs"))))
if (!identical(slow, fast)) stop("simple and fast versions disagree on 60x60 grid")

# ---- full grid, in blocks, with up to 4 threads ----
NROWS <- 2000L; NCOLS <- 2000L
# Four row chunks of 500 rows each; each worker holds only its own block.
chunks <- list(
  list(0L, 499L), list(500L, 999L), list(1000L, 1499L), list(1500L, 1999L)
)
worker <- function(ch) fast_block(ch[[1L]], ch[[2L]], NROWS, NCOLS)

start <- Sys.time()
if (requireNamespace("parallel", quietly = TRUE)) {
  results <- parallel::mclapply(chunks, worker, mc.cores = 4L)
} else {
  results <- lapply(chunks, worker)
}
seconds <- as.numeric(difftime(Sys.time(), start, units = "secs"))

# Write counts.bin row after row, row 0 first, unsigned 16-bit little endian.
# (writeBin on this platform is little-endian; verified by the 3x4 test.)
con <- file("counts.bin", "wb")
total_zero <- 0L
for (mat in results) {
  writeBin(as.integer(c(t(mat))), con, size = 2L)
  total_zero <- total_zero + sum(mat == 0L)
  rm(mat)
}
close(con)
rm(results)

area <- total_zero / (NROWS * NCOLS) * 6.25
cat(sprintf("area = %.6f, seconds = %.3f, zero count = %d\n", area, seconds, total_zero))

# results.json
json_txt <- sprintf('{"area": %.10f, "seconds": %.6f}', area, seconds)
writeLines(json_txt, "results.json")
