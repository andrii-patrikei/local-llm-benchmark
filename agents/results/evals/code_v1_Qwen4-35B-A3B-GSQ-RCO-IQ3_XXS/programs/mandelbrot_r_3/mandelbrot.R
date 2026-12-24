#!/usr/bin/env Rscript
# Mandelbrot counts on a 2000 x 2000 grid, written as uint16 little endian.
# Simple (plain-loop) version tested on 60 x 60 against the fast version.

maxit <- 1000L
NR <- 2000L
NC <- 2000L

# Row-major coordinate vectors: index = i * ncol + j (row i, column j).
grid_coords <- function(nrow, ncol) {
  x <- -2 + 2.5 * (0:(ncol - 1)) / (ncol - 1)
  y <- 1.25 - 2.5 * (0:(nrow - 1)) / (nrow - 1)
  list(cx = rep(x, times = nrow), cy = rep(y, each = ncol))
}

## ---------- simple version: plain loops ----------
count_point <- function(x, y) {
  zr <- 0; zi <- 0
  for (k in 1:maxit) {
    nr <- zr * zr - zi * zi + x
    ni <- 2 * zr * zi + y
    zr <- nr; zi <- ni
    if (zr * zr + zi * zi > 4) return(k)   # |z| > 2 after step k
  }
  0L                                      # never escapes -> in the set
}

simple_counts <- function(nrow, ncol) {
  cc <- grid_coords(nrow, ncol)
  m <- matrix(0L, nrow = nrow, ncol = ncol)
  p <- 0
  for (i in 1:nrow) {
    for (j in 1:ncol) {
      p <- p + 1
      m[i, j] <- count_point(cc$cx[p], cc$cy[p])
    }
  }
  m
}

## ---------- fast version: vectorised over points, compacted ----------
fast_counts <- function(cx, cy, nstep = maxit) {
  n <- length(cx)
  out <- integer(n)
  idx <- seq_len(n)          # original positions of the still-alive points
  zr <- rep(0, n); zi <- rep(0, n)
  cr <- cx; ci <- cy
  m <- n
  for (k in seq_len(nstep)) {
    if (m == 0) break
    nr <- zr * zr - zi * zi + cr
    ni <- 2 * zr * zi + ci
    zr <- nr; zi <- ni
    esc <- (zr * zr + zi * zi) > 4        # |z| > 2
    if (any(esc)) out[idx[esc]] <- k
    keep <- !esc
    if (!any(keep)) { m <- 0; break }
    idx <- idx[keep]; zr <- zr[keep]; zi <- zi[keep]
    cr <- cr[keep]; ci <- ci[keep]
    m <- length(idx)
  }
  out
}

## ---------- test 1: row/column order on a 3 x 4 pattern ----------
p <- matrix(1:12, nrow = 3, ncol = 4)     # column-major storage in R
stopifnot(p[1, 1] == 1, p[2, 1] == 2, p[3, 1] == 3, p[1, 2] == 4, p[3, 4] == 12)
rowmajor <- as.vector(t(p))               # row 0 first, row after row
stopifnot(length(rowmajor) == 12,
          all(rowmajor == c(1, 4, 7, 10, 2, 5, 8, 11, 3, 6, 9, 12)))
cat("order test 3x4: OK\n")

## ---------- test 2: simple vs fast on a 60 x 60 grid ----------
sm <- simple_counts(60, 60)
cc <- grid_coords(60, 60)
fc <- fast_counts(cc$cx, cc$cy)
fm <- matrix(fc, nrow = 60, ncol = 60, byrow = TRUE)   # fc is row-major
stopifnot(identical(as.vector(sm), as.vector(fm)))
cat("60x60 simple == fast: OK\n")

## ---------- full grid: fast version, row blocks, up to 4 threads ----------
xs <- -2 + 2.5 * (0:(NC - 1)) / (NC - 1)
block_rows <- 125L                                   # 16 blocks of 125 rows
starts <- seq(0, NR - 1, by = block_rows)
blocks <- lapply(starts, function(s) s + 0:(min(block_rows, NR - s) - 1))

block_fn <- function(rows) {
  ys <- 1.25 - 2.5 * rows / (NC - 1)
  fast_counts(rep(xs, times = length(rows)), rep(ys, each = NC))
}

ncores <- min(4L, parallel::detectCores())
t0 <- proc.time()
res <- parallel::mclapply(blocks, block_fn, mc.cores = ncores)
seconds <- unname(proc.time()[3] - t0[3])            # time of the fast version

# Write counts.bin: row after row, row 0 first, uint16 little endian.
con <- file("counts.bin", "wb")
for (r in res) writeBin(r, con, size = 2L)
close(con)
stopifnot(file.info("counts.bin")$size == 8000000)

zeros <- 0L
for (r in res) zeros <- zeros + sum(r == 0L)
area <- zeros / (NR * NC) * 6.25

writeLines(sprintf('{"area": %.10g, "seconds": %.6g}', area, seconds), "results.json")
cat(sprintf("full grid done: %d blocks, %d cores, zeros=%d, area=%.6f, seconds=%.3f\n",
            length(res), ncores, zeros, area, seconds))