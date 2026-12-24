# Mandelbrot set: simple + fast (vectorised, parallel blocks), double precision.

# ---- Simple version: plain nested loops ----
compute_simple <- function(nrow, ncol, max_iter = 1000L) {
  counts <- matrix(0L, nrow = nrow, ncol = ncol)
  for (i in 0:(nrow - 1)) {
    y <- 1.25 - 2.5 * i / (nrow - 1)
    for (j in 0:(ncol - 1)) {
      x <- -2 + 2.5 * j / (ncol - 1)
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

# ---- Fast version: vectorised over the active points of one block of rows ----
# Rows i_start .. i_end-1 (0-based), grid of nrow x ncol.
# Returns an integer matrix (block rows x ncol) in row-major logical order.
compute_block_fast <- function(nrow, ncol, i_start, i_end, max_iter = 1000L) {
  nr <- i_end - i_start
  xs <- -2 + 2.5 * (0:(ncol - 1)) / (ncol - 1)
  ys <- 1.25 - 2.5 * (i_start:(i_end - 1)) / (nrow - 1)
  N <- nr * ncol
  # Row-major flattening: row 0 first, within a row column 0 first.
  cr <- rep(xs, times = nr)
  ci <- rep(ys, each = ncol)
  zr <- numeric(N)
  zi <- numeric(N)
  counts <- integer(N)
  idx <- seq_len(N)  # position of each active point in the flat counts array
  for (n in 1:max_iter) {
    zr2 <- zr * zr
    zi2 <- zi * zi
    zr_new <- zr2 - zi2 + cr
    zi_new <- 2.0 * zr * zi + ci
    escaped <- (zr_new * zr_new + zi_new * zi_new) > 4.0
    if (any(escaped)) {
      counts[idx[escaped]] <- n
    }
    keep <- !escaped
    if (!any(keep)) break
    idx <- idx[keep]
    cr <- cr[keep]
    ci <- ci[keep]
    zr <- zr_new[keep]
    zi <- zi_new[keep]
  }
  matrix(counts, nrow = nr, ncol = ncol, byrow = TRUE)
}

compute_fast <- function(nrow, ncol, max_iter = 1000L) {
  compute_block_fast(nrow, ncol, 0L, nrow, max_iter)
}

# ---- Test 1: row/column order of writeBin (3 x 4 pattern) ----
# R writes vectors in column-major order, so a row-major file needs
# as.vector(t(mat)) (column-major traversal of the transpose).
pat <- matrix(1:12, nrow = 3, ncol = 4, byrow = TRUE)  # rows 1-4, 5-8, 9-12
# Round-trip via a temp path.
tmp_path <- tempfile(pattern = "order_test_", fileext = ".bin")
con <- file(tmp_path, open = "wb")
writeBin(as.vector(t(pat)), con, size = 2L, endian = "little")
close(con)
con <- file(tmp_path, open = "rb")
got <- readBin(con, what = "integer", n = 12L, size = 2L, endian = "little")
close(con)
if (!identical(got, 1:12)) {
  stop("Row/column order test failed: got ", paste(got, collapse = ","))
}
cat("Order test (3x4): OK\n")

# ---- Test 2: simple vs fast on 60 x 60 ----
simple60 <- compute_simple(60L, 60L)
fast60 <- compute_fast(60L, 60L)
if (!identical(simple60, fast60)) {
  stop("Simple and fast versions disagree on 60x60 grid")
}
cat("Simple vs fast on 60x60: OK\n")

# ---- Full grid, in blocks, with up to 4 threads ----
NROW <- 2000L
NCOL <- 2000L
BLOCK <- 40L
starts <- seq(0L, NROW - 1L, by = BLOCK)
ends <- pmin(starts + BLOCK, NROW)
blocks <- lapply(seq_along(starts), function(k) list(start = starts[k], end = ends[k]))

ncores <- min(4L, parallel::detectCores())
cat("Using", ncores, "cores, block height", BLOCK, "\n")

worker <- function(b) {
  m <- compute_block_fast(NROW, NCOL, b$start, b$end)
  list(mat = m, nzero = sum(m == 0L))
}

t0 <- Sys.time()
results <- parallel::mclapply(blocks, worker, mc.cores = ncores)
seconds <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
cat("Fast full grid computation:", seconds, "seconds\n")

# Write counts.bin row after row, row 0 first, uint16 little endian.
con <- file("counts.bin", open = "wb")
total_zero <- 0L
for (res in results) {
  writeBin(as.vector(t(res$mat)), con, size = 2L, endian = "little")
  total_zero <- total_zero + res$nzero
}
close(con)
# Free block matrices before writing results (not needed for correctness).
results <- NULL

area <- total_zero / (NROW * NCOL) * 6.25
cat("Area:", area, "  zero count:", total_zero, "\n")

# Write results.json
json_txt <- sprintf('{"area": %.10f, "seconds": %.6f}', area, seconds)
writeLines(json_txt, "results.json")
cat("Wrote counts.bin and results.json\n")
