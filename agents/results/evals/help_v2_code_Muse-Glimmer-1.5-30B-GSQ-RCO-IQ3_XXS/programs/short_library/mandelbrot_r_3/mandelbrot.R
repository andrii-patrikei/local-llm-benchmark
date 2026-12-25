# Mandelbrot counts: simple (plain loops) and fast (vectorised, blocked, parallel).
# Grid: row i, column j (0-based); x = -2 + 2.5*j/(ncols-1),
# y = 1.25 - 2.5*i/(nrows-1). Row 0 is the top.
# Count: first n in 1..1000 with |z| > 2 after z = z^2 + c (z starts at 0);
# 0 if never escapes within 1000 steps.

MAXITER <- 1000L
NROW <- 2000L
NCOL <- 2000L

# ---- Simple version: plain loops, one point at a time. Returns an nrows x ncols
# matrix (logical indexing [i, j], 1-based in R). ----
compute_counts_simple <- function(nrows, ncols, maxiter = MAXITER) {
  counts <- matrix(0L, nrow = nrows, ncol = ncols)
  for (i in 0:(nrows - 1L)) {
    y <- 1.25 - 2.5 * i / (nrows - 1L)
    for (j in 0:(ncols - 1L)) {
      x <- -2 + 2.5 * j / (ncols - 1L)
      zr <- 0.0; zi <- 0.0
      cnt <- 0L
      for (n in 1:maxiter) {
        zr_new <- zr * zr - zi * zi + x
        zi_new <- 2.0 * zr * zi + y
        zr <- zr_new; zi <- zi_new
        if (zr * zr + zi * zi > 4.0) { cnt <- n; break }
      }
      counts[i + 1L, j + 1L] <- cnt
    }
  }
  counts
}

# ---- Fast version, one block of rows at a time. Flat row-major order:
# index = i * ncols + j (0-based), so writing this vector directly gives
# row 0 first, row after row. Only this block's real/imaginary arrays exist. ----
compute_block <- function(i_start, block_rows, nrows, ncols, maxiter = MAXITER) {
  n <- block_rows * ncols
  x <- -2 + 2.5 * (0:(ncols - 1L)) / (ncols - 1L)
  y <- 1.25 - 2.5 * (i_start + 0:(block_rows - 1L)) / (nrows - 1L)
  cr <- rep(x, times = block_rows)   # each row repeats x across columns
  ci <- rep(y, each = ncols)        # each y repeats across the row
  zr <- numeric(n); zi <- numeric(n)
  counts <- integer(n)
  idx <- seq_len(n)  # still-active points
  for (nstep in 1:maxiter) {
    if (length(idx) == 0L) break
    zr_i <- zr[idx]; zi_i <- zi[idx]
    nr <- zr_i * zr_i - zi_i * zi_i + cr[idx]
    ni <- 2.0 * zr_i * zi_i + ci[idx]
    esc <- (nr * nr + ni * ni) > 4.0
    if (any(esc)) counts[idx[esc]] <- nstep
    keep <- !esc
    idx <- idx[keep]
    zr[idx] <- nr[keep]; zi[idx] <- ni[keep]
  }
  counts
}

# Fast version for a whole grid. Blocks are computed in parallel batches
# (up to 4 forks) and each batch is returned as a list of flat vectors.
# Keeping only a few blocks at a time keeps memory far below 1 GB.
compute_counts_fast <- function(nrows, ncols, maxiter = MAXITER,
                               block_rows = 25L, nthreads = 4L,
                               batch_blocks = 8L) {
  starts <- seq(0L, nrows - 1L, by = block_rows)
  blocks <- lapply(starts, function(s) {
    min(block_rows, nrows - s)
  })
  out <- vector("list", length(starts))
  for (b0 in seq(1L, length(starts), by = batch_blocks)) {
    b1 <- min(length(starts), b0 + batch_blocks - 1L)
    jobs <- lapply(b0:b1, function(k) {
      list(start = starts[k], rows = blocks[[k]])
    })
    res <- parallel::mclapply(jobs, function(job) {
      compute_block(job$start, job$rows, nrows, ncols, maxiter)
    }, mc.cores = min(nthreads, length(jobs)), mc.preschedule = FALSE)
    for (k in b0:b1) out[[k]] <- res[[k - b0 + 1L]]
  }
  # Assemble a matrix for comparison / area checks (only used on small grids
  # and for the zero count; the full-grid run writes blocks directly).
  flat <- unlist(out)
  matrix(flat, nrow = nrows, ncol = ncols, byrow = TRUE)
}

# ---- Ordering test on a 3 x 4 pattern first: row-major flat order, and
# writeBin(size=2, endian="little") must read back in the same order. ----
test_ordering <- function() {
  pat <- matrix(1:12, nrow = 3, ncol = 4, byrow = TRUE)
  stopifnot(pat[1, 1] == 1L, pat[1, 4] == 4L, pat[2, 1] == 5L, pat[3, 4] == 12L)
  flat <- as.vector(t(pat))  # row-major: 1,2,...,12
  stopifnot(all(flat == 1:12))
  f <- tempfile()
  con <- file(f, open = "wb"); writeBin(as.integer(flat), con, size = 2L,
                                         endian = "little"); close(con)
  back <- readBin(f, integer(), n = 12, size = 2L, endian = "little")
  stopifnot(all(back == 1:12))
  unlink(f)
  # Also confirm compute_block's cr/ci layout on a tiny grid against the
  # simple version (this is the real row/column check).
  stopifnot(identical(as.integer(compute_block(0L, 3L, 3L, 4L, 1000L)),
                      as.integer(as.vector(t(compute_counts_simple(3L, 4L))))))
  invisible(NULL)
}
test_ordering()
cat("ordering test passed\n")

# ---- Small-grid check: simple vs fast must agree exactly (60 x 60). ----
small_simple <- compute_counts_simple(60L, 60L)
small_fast <- compute_counts_fast(60L, 60L, block_rows = 10L, nthreads = 4L)
stopifnot(all(small_simple == small_fast))
cat("small grid (60x60): simple and fast agree\n")

# ---- Full grid with the fast version, writing blocks as they are computed. ----
# Recompute block-by-block in parallel batches; never hold a 2000x2000
# floating-point / complex array (the integer counts of one batch only).
t0 <- proc.time()[3]
starts <- seq(0L, NROW - 1L, by = 25L)
nzero <- 0L
con <- file("counts.bin", open = "wb")
for (b0 in seq(1L, length(starts), by = 8L)) {
  b1 <- min(length(starts), b0 + 7L)
  jobs <- lapply(b0:b1, function(k) {
    list(start = starts[k], rows = min(25L, NROW - starts[k]))
  })
  res <- parallel::mclapply(jobs, function(job) {
    compute_block(job$start, job$rows, NROW, NCOL, MAXITER)
  }, mc.cores = 4L, mc.preschedule = FALSE)
  for (blk in res) {
    writeBin(as.integer(blk), con, size = 2L, endian = "little")
    nzero <- nzero + sum(blk == 0L)
  }
}
close(con)
seconds <- proc.time()[3] - t0
area <- nzero / (NROW * NCOL) * 6.25
stopifnot(file.size("counts.bin") == 8000000L)
cat(sprintf("full grid: area=%.6f seconds=%.2f zero=%d\n", area, seconds, nzero))
writeLines(sprintf('{"area": %.10f, "seconds": %.6f}', area, seconds),
           "results.json")
