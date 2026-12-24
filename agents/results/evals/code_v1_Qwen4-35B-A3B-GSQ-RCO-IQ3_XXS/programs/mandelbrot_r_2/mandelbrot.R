#!/usr/bin/env Rscript
# Mandelbrot set counts: simple loop version + fast vectorised version (up to 4 threads).
# Grid: 2000 rows i, 2000 columns j, x = -2 + 2.5*j/1999, y = 1.25 - 2.5*i/1999.
# count(i,j) = smallest n in 1..1000 with |z_n| > 2 (z_0 = 0, z_{n} = z_{n-1}^2 + c), else 0.

NROW <- 2000L
NCOL <- 2000L
MAXIT <- 1000L
CORES <- 4L

## ---------------------------------------------------------------- checks ----
# R stores matrices column by column: verify on a 3 x 4 pattern.
# Rows of p are 1:4, 5:8, 9:12, so p[2,1] must be 5 (column-major storage).
p <- matrix(1:12, nrow = 3L, ncol = 4L, byrow = TRUE)
stopifnot(p[1, 1] == 1, p[2, 1] == 5, p[3, 1] == 9,
          p[1, 4] == 4, p[2, 4] == 8, p[3, 4] == 12)
# row-major (row 0 first) flattening of such a matrix
stopifnot(identical(as.vector(t(p)), 1:12))
cat("3x4 pattern check: column-major storage and row-major flattening OK\n")

## ------------------------------------------------------- simple version ----
# Plain scalar loops, row by row, column by column.
mandel_simple <- function(nrow, ncol, maxit = MAXIT) {
  counts <- matrix(0L, nrow = nrow, ncol = ncol)
  for (i in seq_len(nrow)) {
    y <- 1.25 - 2.5 * (i - 1) / (nrow - 1)
    for (j in seq_len(ncol)) {
      x <- -2 + 2.5 * (j - 1) / (ncol - 1)
      zr <- 0; zi <- 0
      cnt <- 0L
      for (n in seq_len(maxit)) {
        zr2 <- zr * zr
        zi2 <- zi * zi
        nr <- zr2 - zi2 + x
        ni <- 2 * zr * zi + y
        zr <- nr
        zi <- ni
        if (zr * zr + zi * zi > 4) { cnt <- n; break }
      }
      counts[i, j] <- cnt
    }
  }
  counts
}

## --------------------------------------------------------- fast version ----
# Vectorised over a set of rows, with compaction (only points that have not
# escaped yet are carried through the next iteration).  Returns the counts of
# the given rows as one integer vector, row after row (row-major order).
mandel_fast_rows <- function(rows, nrow_total, ncol, maxit = MAXIT) {
  nr <- length(rows)
  n <- nr * ncol
  xv <- -2 + 2.5 * (seq_len(ncol) - 1) / (ncol - 1)
  yv <- 1.25 - 2.5 * (rows - 1) / (nrow_total - 1)
  x <- rep(xv, times = nr)          # row-major: x repeats within a row
  y <- rep(yv, each = ncol)         # y constant along a row
  out <- rep(0L, n)
  alive <- seq_len(n)
  n_alive <- n
  xr <- x
  xi <- y
  xa <- x
  ya <- y
  it <- 0L
  while (it < maxit && n_alive > 0L) {
    it <- it + 1L
    zr2 <- xr * xr
    zi2 <- xi * xi
    esc <- (zr2 + zi2) > 4
    nr <- zr2 - zi2 + xa
    ni <- 2 * xr * xi + ya
    if (any(esc)) {
      out[alive[esc]] <- it
      keep <- !esc
      alive <- alive[keep]
      n_alive <- length(alive)
      if (n_alive == 0L) break
      xr <- xr[keep]
      xi <- xi[keep]
      xa <- xa[keep]
      ya <- ya[keep]
      nr <- nr[keep]
      ni <- ni[keep]
    }
    xr <- nr
    xi <- ni
  }
  out
}

# One worker task: a list of row segments (interleaved over the workers for
# load balancing); each segment is a contiguous block of rows.
mandel_task <- function(segs, nrow_total, ncol, maxit = MAXIT) {
  res <- vector("list", length(segs))
  for (k in seq_along(segs)) {
    res[[k]] <- mandel_fast_rows(segs[[k]], nrow_total, ncol, maxit)
    invisible(gc())          # keep the worker's heap small
  }
  res
}

## ---------------------------------------------------- small grid test ------
SMALL <- 60L
simple_small <- mandel_simple(SMALL, SMALL)
# sanity check by hand: c = 0.5 + 0i escapes at step 5 (0.5,0.75,1.0625,1.6289,3.153)
stopifnot(simple_small[30, 60] == 5L)        # near c = 0.5: escapes at step 5
stopifnot(simple_small[1, 1] == 1L)          # c = -2 + 1.25i, |c| > 2 -> escapes at step 1
cat("simple 60x60 done\n")

fast_small <- mandel_fast_rows(seq_len(SMALL), SMALL, SMALL)
stopifnot(identical(as.vector(t(simple_small)), fast_small))
cat("small grid (60x60): simple and fast versions agree\n")

## ------------------------------------------------------- full grid ---------
SEGS <- 20L                       # 20 segments of 100 rows
seg_rows <- split(seq_len(NROW), ceiling(seq_len(NROW) / (NROW / SEGS)))
task_ids <- vector("list", CORES)
tasks <- vector("list", CORES)
for (k in seq_len(CORES)) {
  ids <- seq(k, length(seg_rows), by = CORES)   # interleaved -> load balancing
  task_ids[[k]] <- ids
  tasks[[k]] <- seg_rows[ids]
}

invisible(gc())          # small heap before forking -> small heap in the workers
t0 <- proc.time()
res <- parallel::mclapply(tasks, mandel_task, nrow_total = NROW, ncol = NCOL,
                          maxit = MAXIT, mc.cores = CORES)
elapsed <- (proc.time() - t0)[["elapsed"]]
stopifnot(!inherits(res, "try-error"))

# put the segments back in row order (mclapply returned them per worker)
pieces <- vector("list", length(seg_rows))
for (a in seq_along(res)) {
  for (b in seq_along(res[[a]])) pieces[[task_ids[[a]][b]]] <- res[[a]][[b]]
}
chunks <- unlist(pieces, use.names = FALSE)     # row-major, row 0 first
stopifnot(length(chunks) == NROW * NCOL)

area <- mean(chunks == 0L) * 6.25
cat(sprintf("full grid done in %.2f s, area = %.6f\n", elapsed, area))

# spot check: random points of the full grid, scalar loop vs. fast result
set.seed(123)
ri <- sample(seq_len(NROW), 12L)
rj <- sample(seq_len(NCOL), 12L)
for (k in seq_along(ri)) {
  i <- ri[k]; j <- rj[k]
  x <- -2 + 2.5 * (j - 1) / (NCOL - 1)
  y <- 1.25 - 2.5 * (i - 1) / (NROW - 1)
  zr <- 0; zi <- 0; cnt <- 0L
  for (n in seq_len(MAXIT)) {
    zr2 <- zr * zr; zi2 <- zi * zi
    nr <- zr2 - zi2 + x; ni <- 2 * zr * zi + y
    zr <- nr; zi <- ni
    if (zr * zr + zi * zi > 4) { cnt <- n; break }
  }
  stopifnot(chunks[(i - 1L) * NCOL + j] == cnt)
}
cat("spot check on 12 random full-grid points OK\n")

## ---------------------------------------------------------- output ---------
con <- file("counts.bin", "wb")
writeBin(chunks, con, size = 2L, endian = "little")
close(con)
sz <- file.info("counts.bin")$size
stopifnot(!is.na(sz), sz == 8000000)

json <- sprintf('{"area": %.6f, "seconds": %.3f}', area, elapsed)
cat(json, file = "results.json")
cat("wrote counts.bin (", sz, " bytes ) and results.json\n", sep = "")