#!/usr/bin/env Rscript
## Mandelbrot set counts on a 2000 x 2000 grid.
##   simple version : plain scalar loops  (checked on a 60 x 60 grid)
##   fast version   : vectorised blocks, run with up to 4 threads (parallel)
## Writes counts.bin (uint16, little endian, row after row) and results.json

suppressPackageStartupMessages(library(parallel))

NROW  <- 2000L
NCOL  <- 2000L
MAXIT <- 1000L
X0    <- -2      # real part starts at -2
SPAN  <- 2.5     # x in [-2, 0.5], y in [1.25, -1.25]
YTOP  <- 1.25

## grid coordinates: row i (0-based) is the top of the picture
x_of <- function(j, ncol) X0 + SPAN * j / (ncol - 1)
y_of <- function(i, nrow) YTOP - SPAN * i / (nrow - 1)

## ---------------------------------------------------------------- simple --
## count of one point: number n (1..maxit) of the first step after which
## |z| > 2, or 0 when it never happens (point belongs to the set)
mandel_one <- function(cx, cy, maxit) {
  zr <- 0
  zi <- 0
  for (n in seq_len(maxit)) {
    nzr <- zr * zr - zi * zi + cx     # new real part, from the old z
    nzi <- (2 * zr) * zi + cy         # new imaginary part, from the old z
    zr <- nzr
    zi <- nzi
    if (zr * zr + zi * zi > 4) return(n)   # first step with |z| > 2
  }
  0L
}

## plain nested loops over the grid, result[i+1, j+1] = count of (i, j)
simple_grid <- function(nrow, ncol, maxit) {
  out <- matrix(0L, nrow, ncol)
  for (i in seq_len(nrow)) {
    y <- y_of(i - 1L, nrow)
    for (j in seq_len(ncol)) {
      out[i, j] <- mandel_one(x_of(j - 1L, ncol), y, maxit)
    }
  }
  out
}

## ------------------------------------------------------------------ fast --
## one block of rows, vectorised over all points of the block.
## yvec = imaginary parts of the block rows, xvec = real parts of all columns.
## returns counts as a flat vector in ROW-MAJOR order (row 0 first, column 0 first)
fast_block <- function(yvec, xvec, maxit) {
  nr <- length(yvec)
  nc <- length(xvec)
  n  <- nr * nc
  cnt <- integer(n)
  X <- rep(xvec, times = nr)          # X[(i-1)*nc + j]
  Y <- rep(yvec, each = nc)
  act <- seq_len(n)                   # points that have not escaped yet
  zr <- rep(0, n)
  zi <- rep(0, n)
  for (it in seq_len(maxit)) {
    cx <- X[act]
    cy <- Y[act]
    nzr <- zr * zr - zi * zi + cx     # new real part, from the old z
    nzi <- (2 * zr) * zi + cy         # new imaginary part, from the old z
    zr <- nzr
    zi <- nzi
    keep <- (zr * zr + zi * zi) <= 4  # still inside the circle |z| <= 2
    nkeep <- sum(keep)
    if (nkeep == length(keep)) next   # everybody stays: nothing to do
    cnt[act[!keep]] <- it
    if (nkeep == 0L) break
    act <- act[keep]
    zr <- zr[keep]
    zi <- zi[keep]
  }
  cnt
}

## full grid with the fast version, rows split into blocks, up to 4 threads
fast_grid <- function(nrow, ncol, maxit) {
  ncores <- min(4L, max(1L, parallel::detectCores()))
  xvec <- x_of(seq_len(ncol) - 1L, ncol)
  yall <- y_of(seq_len(nrow) - 1L, nrow)
  nblocks <- 4L * ncores
  rowsper <- ceiling(nrow / nblocks)
  starts <- seq(1L, nrow, by = rowsper)
  ranges <- lapply(starts, function(s) {
    e <- min(nrow, s + rowsper - 1L)
    s:e
  })
  job <- function(r) fast_block(yall[r], xvec, maxit)
  res <- tryCatch(
    parallel::mclapply(ranges, job, mc.cores = ncores, mc.preschedule = FALSE),
    error = function(e) lapply(ranges, job))   # fall back to one core
  unlist(res, use.names = FALSE)
}

## --------------------------------------------------------------- checks --
## (a) row/column order on a 3 x 4 pattern (R stores matrices column-wise!)
p34 <- simple_grid(3L, 4L, MAXIT)
f34 <- matrix(fast_block(y_of(0:2, 3L), x_of(0:3, 4L), MAXIT),
              nrow = 3L, ncol = 4L, byrow = TRUE)
stopifnot(identical(p34, f34))
cat("3x4 order test: simple == fast  (row 0 is the top, y =",
    y_of(0, 3L), ")\n")
## hand-checked points on that pattern
cat("  (0,0) c =", x_of(0, 4L), "+", y_of(0, 3L), "i ->", p34[1, 1],
    "  (0,3) c =", x_of(3, 4L), "+", y_of(0, 3L), "i ->", p34[1, 4], "\n")

## (b) known values
stopifnot(mandel_one(0.5, 0, MAXIT) == 5L)      # 0.5 -> 0.75 -> 1.0625 -> ...
stopifnot(mandel_one(0, 0, MAXIT) == 0L)        # c = 0 stays at 0
stopifnot(mandel_one(-2, 0, MAXIT) == 0L)       # c = -2 stays on the boundary
stopifnot(mandel_one(3, 0, MAXIT) == 1L)        # |c| > 2 escapes at once
cat("hand checks ok\n")

## (c) simple vs fast on the small 60 x 60 grid of the same region
t0 <- proc.time()
s60 <- simple_grid(60L, 60L, MAXIT)
f60 <- matrix(fast_block(y_of(0:59, 60L), x_of(0:59, 60L), MAXIT),
              nrow = 60L, ncol = 60L, byrow = TRUE)
stopifnot(identical(s60, f60))
## the parallel block driver must give the same counts as well
p60 <- matrix(fast_grid(60L, 60L, MAXIT), nrow = 60L, ncol = 60L, byrow = TRUE)
stopifnot(identical(s60, p60))
cat("60x60 test: simple == fast == parallel blocks, identical counts\n")
cat("  simple:", round((proc.time() - t0)[3], 2), "s\n")

## ------------------------------------------------------------ full grid --
t0 <- proc.time()
counts <- fast_grid(NROW, NCOL, MAXIT)
elapsed <- (proc.time() - t0)[3]
stopifnot(length(counts) == NROW * NCOL, all(counts >= 0L), all(counts <= MAXIT))
cat("fast full grid:", format(elapsed), "s\n")

con <- file("counts.bin", "wb")
writeBin(as.integer(counts), con, size = 2L, endian = "little")
close(con)

area <- mean(counts == 0L) * (SPAN * SPAN)   # 6.25 = area of the region
cat(sprintf("area = %.6f  (share %.6f)\n", area, mean(counts == 0L)))
writeLines(sprintf('{"area": %.10f, "seconds": %.3f}', area, elapsed),
           "results.json")
cat("wrote counts.bin (", file.info("counts.bin")$size, " bytes) and results.json\n")