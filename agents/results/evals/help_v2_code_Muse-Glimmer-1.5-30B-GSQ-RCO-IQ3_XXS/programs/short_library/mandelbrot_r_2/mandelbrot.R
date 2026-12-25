# Mandelbrot set, double precision.
# Simple version: plain loops.
# Fast version: vectorised over active (not yet escaped) points, in row blocks,
#   run in parallel with up to 4 threads (parallel::mclapply).
# Memory: only one batch of row blocks (<= 4 blocks) is held at a time;
#   no 2000x2000 floating-point / complex array is ever created.
# Output order: row-major (row 0 first), unsigned 16-bit little-endian.

MAXITER <- 1000L

# ---- simple version ---------------------------------------------------------
# Returns an nrow x ncol matrix (R indexing 1-based). Row 1 is the top.
mandelbrot_simple <- function(nrow, ncol, maxiter = MAXITER) {
  counts <- matrix(0L, nrow = nrow, ncol = ncol)
  for (i in 0:(nrow - 1)) {
    y <- 1.25 - 2.5 * i / (nrow - 1)
    for (j in 0:(ncol - 1)) {
      x <- -2 + 2.5 * j / (ncol - 1)
      zr <- 0.0; zi <- 0.0
      cnt <- 0L
      for (n in 1:maxiter) {
        # z = z^2 + c  (double precision)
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

# ---- fast version -----------------------------------------------------------
# Computes counts for the given rows (0-based) of a grid with the given
# number of rows / columns. Returns an integer vector in row-major order
# (first row's columns, then the next row, ...). Vectorised over the
# still-active points only; escaped points are dropped from the vectors.
mandelbrot_fast_rows <- function(rows, nrow, ncol, maxiter = MAXITER) {
  nr <- length(rows)
  x_vals <- -2 + 2.5 * (0:(ncol - 1)) / (ncol - 1)
  y_vals <- 1.25 - 2.5 * rows / (nrow - 1)
  cx <- rep(x_vals, times = nr)
  cy <- rep(y_vals, each = ncol)
  idx <- seq_along(cx)
  zr <- numeric(length(cx))
  zi <- numeric(length(cx))
  counts <- integer(length(cx))
  for (n in 1:maxiter) {
    if (length(idx) == 0) break
    zr_new <- zr * zr - zi * zi + cx
    zi_new <- 2.0 * zr * zi + cy
    escaped <- (zr_new * zr_new + zi_new * zi_new) > 4.0
    if (any(escaped)) {
      counts[idx[escaped]] <- n
      keep <- !escaped
      idx <- idx[keep]; cx <- cx[keep]; cy <- cy[keep]
      zr <- zr_new[keep]; zi <- zi_new[keep]
    } else {
      zr <- zr_new; zi <- zi_new
    }
  }
  counts
}
# ---- tests -----------------------------------------------------------------
# 1) Row/column order on a small 3 x 4 pattern, including the binary order.
pattern <- matrix(1:12, nrow = 3, ncol = 4, byrow = TRUE)  # rows: 1-4, 5-8, 9-12
con <- rawConnection(raw(0), "r+")
writeBin(as.integer(as.vector(t(pattern))), con, size = 2, endian = "little")
# as.vector(t(m)) is row-major; verify by reading back.
seek(con, 0)
back <- readBin(con, what = "integer", n = 12, size = 2, endian = "little", signed = FALSE)
close(con)
stopifnot(identical(back, as.integer(as.vector(t(pattern)))))
stopifnot(identical(as.vector(t(pattern)), 1:12))

# 2) Simple vs fast on a 60 x 60 grid of the same region.
t0 <- Sys.time()
simple60 <- mandelbrot_simple(60, 60)
fast60 <- mandelbrot_fast_rows(0:59, 60, 60)
fast60_mat <- matrix(fast60, nrow = 60, ncol = 60, byrow = TRUE)
stopifnot(identical(simple60, fast60_mat))
cat(sprintf("60x60 simple vs fast identical; simple took %.2f s\n",
            as.numeric(difftime(Sys.time(), t0, units = "secs"))))

# ---- full grid, in parallel batches of row blocks ---------------------------
N <- 2000L
BLOCK <- 50L            # rows per block
NC <- 4L               # up to 4 threads
row_blocks <- split(0:(N - 1), rep(seq_len(N %/% BLOCK), each = BLOCK))
stopifnot(all(lengths(row_blocks) == BLOCK))

start <- Sys.time()
con <- file("counts.bin", "wb")
zero_count <- 0L
total <- 0L
on.exit(close(con), add = TRUE)  # safety; closed explicitly below

# Process blocks in batches of NC (one per thread), write each batch at once.
for (b in seq(1, length(row_blocks), by = NC)) {
  batch <- row_blocks[b:min(b + NC - 1, length(row_blocks))]
  results <- parallel::mclapply(batch, function(r) mandelbrot_fast_rows(r, N, N),
                                mc.cores = NC)
  for (res in results) {
    writeBin(res, con, size = 2, endian = "little")
    zero_count <- zero_count + sum(res == 0L)
    total <- total + length(res)
  }
}
close(con)
seconds <- as.numeric(difftime(Sys.time(), start, units = "secs"))
stopifnot(total == 4000000L)
area <- zero_count / total * 6.25

# Write results.json (plain text, no extra packages).
json <- sprintf('{"area": %.10f, "seconds": %.6f}', area, seconds)
writeLines(json, "results.json")
cat(sprintf("full grid: area=%.6f seconds=%.2f zero=%d\n", area, seconds, zero_count))
