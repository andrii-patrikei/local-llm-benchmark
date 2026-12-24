N <- 2000
steps <- 1000

simple <- function(x, y) {
  a <- 0
  b <- 0
  for (n in 1:steps) {
    t <- a * a - b * b + x
    b <- 2 * a * b + y
    a <- t
    if (a * a + b * b > 4) return(n)
  }
  0
}

block <- function(rows, n) {                                # one row of the result for each row of the grid
  x <- rep(-2 + 2.5 * (0:(n - 1)) / (n - 1), times = length(rows))
  y <- rep(1.25 - 2.5 * rows / (n - 1), each = n)
  out <- integer(length(x))
  q <- (x - 0.25)^2 + y^2                                   # the two largest parts of the set need no steps
  left <- which(!(q * (q + x - 0.25) <= 0.25 * y^2 | (x + 1)^2 + y^2 <= 0.0625))
  x <- x[left]
  y <- y[left]
  a <- b <- numeric(length(left))
  for (k in 1:steps) {
    t <- a * a - b * b + x
    b <- 2 * a * b + y
    a <- t
    gone <- a * a + b * b > 4
    if (any(gone)) {
      out[left[gone]] <- k
      stay <- !gone
      left <- left[stay]; x <- x[stay]; y <- y[stay]; a <- a[stay]; b <- b[stay]
    }
  }
  out                                                       # point after point, row after row
}

small <- as.vector(sapply(0:59, function(i) sapply(0:59, function(j) simple(-2 + 2.5 * j / 59, 1.25 - 2.5 * i / 59))))
stopifnot(all(block(0:59, 60) == small))
start <- Sys.time()
parts <- parallel::mclapply(split(0:(N - 1), rep(1:100, each = 20)), block, n = N, mc.cores = 4, mc.preschedule = FALSE)
seconds <- as.numeric(difftime(Sys.time(), start, units = "secs"))
counts <- unlist(parts, use.names = FALSE)
f <- file("counts.bin", "wb")
writeBin(counts, f, size = 2, endian = "little")
close(f)
writeLines(sprintf('{"area": %.10g, "seconds": %.3f}', mean(counts == 0) * 6.25, seconds), "results.json")
