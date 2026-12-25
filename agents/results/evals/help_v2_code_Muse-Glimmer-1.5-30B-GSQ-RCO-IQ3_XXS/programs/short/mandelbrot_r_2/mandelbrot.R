#!/usr/bin/env Rscript
# Mandelbrot counts: double precision, blocked / vectorised, <= 4 threads.
# Grid: row i (0-based, top first), column j (0-based).
#   x = -2 + 2.5 * j / (ncols-1)
#   y =  1.25 - 2.5 * i / (nrows-1)
# Count: first n in 1..maxIter with |z| > 2 after z = z^2 + c, starting z = 0.
#        0 if none within maxIter.

MAX_ITER <- 1000L

# ---- simple version: plain scalar loops ----
compute_simple <- function(nrows, ncols, max_iter = MAX_ITER) {
  counts <- matrix(0L, nrow = nrows, ncol = ncols)
  for (i in 0:(nrows - 1)) {
    y <- 1.25 - 2.5 * i / (nrows - 1)
    for (j in 0:(ncols - 1)) {
      x <- -2 + 2.5 * j / (ncols - 1)
      zr <- 0.0
      zi <- 0.0
      cnt <- 0L
      for (n in 1:max_iter) {
        zr_new <- zr * zr - zi * zi + x
        zi_new <- 2.0 * zr * zi + y
        zr <- zr_new
        zi <- zi_new
        if (zr * zr + zi * zi > 4.0) {
          cnt <- n
          break
        }
      }
      counts[i + 1, j + 1] <- cnt
    }
  }
  counts
}

# ---- fast version: vectorised over columns, shrinking active set ----
# Returns an nrows_block x ncols integer matrix (rows in order).
compute_fast_block <- function(i_start, i_end, nrows, ncols, max_iter = MAX_ITER) {
  nr <- i_end - i_start + 1L
  counts <- matrix(0L, nrow = nr, ncol = ncols)
  x_all <- -2 + 2.5 * (0:(ncols - 1)) / (ncols - 1)
  for (r in 1:nr) {
    i <- i_start + r - 1L
    y <- 1.25 - 2.5 * i / (nrows - 1)
    idx <- seq_len(ncols)          # active columns
    xa <- x_all                    # x for active columns
    zr <- rep(0.0, ncols)
    zi <- rep(0.0, ncols)
    for (n in 1:max_iter) {
      if (length(idx) == 0L) break
      zr_new <- zr * zr - zi * zi + xa
      zi_new <- 2.0 * zr * zi + y
      escaped <- (zr_new * zr_new + zi_new * zi_new) > 4.0
      if (any(escaped)) {
        counts[r, idx[escaped]] <- n
      }
      keep <- !escaped
      if (!any(keep)) break
      idx <- idx[keep]
      xa <- xa[keep]
      zr <- zr_new[keep]
      zi <- zi_new[keep]
    }
  }
  counts
}

# Worker: compute one row block and write it row-by-row (row 0 first) as
# uint16 little-endian. R matrices are column-major, so write t(counts):
# column-major traversal of t(counts) visits the original rows in order.
# Returns only the number of zero counts, so the main process never holds
# the full grid in memory.
compute_and_write_block <- function(i_start, i_end, nrows, ncols, chunk_file) {
  counts <- compute_fast_block(i_start, i_end, nrows, ncols)
  nzero <- sum(counts == 0L)
  con <- file(chunk_file, open = "wb")
  writeBin(as.integer(t(counts)), con, size = 2L)
  close(con)
  nzero
}

# ---- test row/column order on a 3 x 4 pattern ----
{
  pat <- matrix(1:12, nrow = 3, ncol = 4, byrow = TRUE)
  con <- file("order_test.bin", open = "wb")
  writeBin(as.integer(t(pat)), con, size = 2L)
  close(con)
  raw_bytes <- as.integer(readBin("order_test.bin", n = 24L, what = raw()))
  unlink("order_test.bin")
  expected <- as.integer(rbind(1:12, rep(0L, 12)))  # low byte, zero byte, ...
  # rbind gives columns; flatten column-major would be wrong, build directly:
  expected <- as.integer(unlist(lapply(1:12, function(v) c(v, 0L))))
  stopifnot(identical(raw_bytes, expected))
  cat("order test (3x4 row-major) passed\n")
}

# ---- test simple vs fast on 60 x 60 ----
{
  simple <- compute_simple(60L, 60L)
  fast <- compute_fast_block(0L, 59L, 60L, 60L)
  stopifnot(identical(simple, fast))
  cat("simple vs fast on 60x60 passed\n")
}

# ---- full grid, in row blocks, parallel over blocks ----
NROWS <- 2000L
NCOLS <- 2000L
ncores <- min(4L, parallel::detectCores())
# Four blocks of 500 rows (fewer blocks if fewer cores).
block_rows <- ceiling(NROWS / ncores)
starts <- seq(0L, NROWS - 1L, by = block_rows)
ends <- pmin(starts + block_rows - 1L, NROWS - 1L)
chunk_files <- paste0("chunk_", seq_along(starts), ".bin")

t0 <- Sys.time()
if (ncores > 1L) {
  nz <- parallel::mclapply(seq_along(starts), function(k) {
    compute_and_write_block(starts[k], ends[k], NROWS, NCOLS, chunk_files[k])
  }, mc.cores = ncores)
} else {
  nz <- lapply(seq_along(starts), function(k) {
    compute_and_write_block(starts[k], ends[k], NROWS, NCOLS, chunk_files[k])
  })
}
seconds <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

# Concatenate chunks in row order (no grid held in memory).
status <- system(paste("cat", paste(chunk_files, collapse = " "), "> counts.bin"))
if (!file.exists("counts.bin") ||
    file.info("counts.bin")$size != 8000000) {
  stop("counts.bin has wrong size")
}
# Remove chunk files (they have been concatenated).
unlink(chunk_files)

area <- sum(unlist(nz)) / (NROWS * NCOLS) * 6.25
cat(sprintf("area=%.6f seconds=%.3f ncores=%d\n", area, seconds, ncores))

# Write results.json (plain, no package needed)
json_txt <- sprintf('{"area": %.6f, "seconds": %.3f}', area, seconds)
writeLines(json_txt, "results.json")
