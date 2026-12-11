#!/usr/bin/env Rscript
# Logistic map benchmark in R: x(n+1) = 4*x(n)*(1-x(n)), x(0) = 0.1, steps 0..399.
# double (53 bits) vs Rmpfr at 128 / 256 bits; reference at 2048 bits.
suppressMessages(library(Rmpfr))

STEPS  <- 400L          # reported steps n = 0..399 (x(0) given; 399 map iterations)
THRESH <- 1e-6

fmt_num <- function(v) {   # CSV-safe formatting (handles Inf/NaN)
  ifelse(is.infinite(v), ifelse(v > 0, "Inf", "-Inf"),
         ifelse(is.nan(v), "NaN", sprintf("%.6f", v)))
}

write_csv <- function(path, header, rows) {
  if (file.exists(path)) {
    cat(paste(rows, collapse = "\n"), "\n", sep = "", file = path, append = TRUE)
  } else {
    writeLines(c(header, rows), path)
  }
}

## ---------- 1. reference at 2048 bits ----------
ref <- vector("list", STEPS)          # ref[[i]] = x(i-1)
x <- mpfr("0.1", precBits = 2048)
for (i in seq_len(STEPS)) {
  ref[[i]] <- x
  x <- 4 * x * (1 - x)
}
ref_rows <- vapply(seq_len(STEPS),
                   function(i) sprintf("%d,%s", i - 1L, formatMpfr(ref[[i]], digits = 60)),
                   character(1))
write_csv("reference.csv", "step,x", ref_rows)
cat(sprintf("reference.csv written: %d steps (0..%d); x(200) = %s...\n",
            STEPS, STEPS - 1L, substr(formatMpfr(ref[[201]], digits = 20), 1, 30)))

## ---------- 2. accuracy runs ----------
run_map <- function(bits) {
  ed <- numeric(STEPS)                # |x(n) - ref(n)|; ed[i] <-> step i-1
  if (bits == 53L) {
    x <- 0.1                          # double: R parses "0.1" correctly rounded to 53 bits
  } else {
    x <- mpfr("0.1", precBits = bits) # from the STRING "0.1", round-to-nearest (rnd.mode "N")
  }
  for (i in seq_len(STEPS)) {
    e <- abs(x - ref[[i]])            # mixed precision -> computed at 2048 bits
    ed[i] <- as.numeric(e)
    x <- 4 * x * (1 - x)
  }
  list(ed = ed, first_bad = if (any(ed > THRESH)) which(ed > THRESH)[1] - 1L else NA_integer_)
}

err_rows <- list(); acc_rows <- list()
for (bits in c(53L, 128L, 256L)) {
  r <- run_map(bits)
  le <- suppressWarnings(log10(r$ed))
  le[r$ed <= 0] <- -Inf
  err_rows[[as.character(bits)]] <- vapply(seq_len(STEPS),
        function(i) sprintf("R,%d,%d,%s", bits, i - 1L, fmt_num(le[i])), character(1))
  acc_rows[[as.character(bits)]] <- sprintf("R,%d,%d", bits, r$first_bad)
  cat(sprintf("bits=%3d  first_bad_step=%4d   |err|(200)=%.3e   |err|(250)=%.3e\n",
              bits, r$first_bad, r$ed[201], r$ed[251]))
}
write_csv("errors.csv", "language,bits,step,log10_abs_err", unlist(err_rows))
write_csv("accuracy.csv", "language,bits,first_bad_step", unlist(acc_rows))

## ---------- 3. speed ----------
CHUNK <- 1e6
time_map <- function(bits, N) {
  if (bits == 53L) {
    x <- 0.1
    t <- system.time({
      done <- 0
      while (done < N) {
        m <- min(CHUNK, N - done)
        for (i in seq_len(m)) x <- 4 * x * (1 - x)
        done <- done + m
      }
    })
  } else {
    x <- mpfr("0.1", precBits = bits)
    t <- system.time(for (i in seq_len(N)) x <- 4 * x * (1 - x))
  }
  unname(t[["elapsed"]])
}

spd_rows <- list()
for (bits in c(53L, 128L, 256L)) {
  N0 <- 1e4                                   # calibrate, starting at N = 1e4 ...
  t0 <- time_map(bits, N0)
  while (t0 < 0.01 && N0 < 1e9) {             # clock here has ~1 ms granularity:
    N0 <- N0 * 100                            # grow N0 until elapsed is measurable
    t0 <- time_map(bits, N0)
  }
  N  <- signif(max(1e4, N0 * 2.5 / t0), 2)    # ... scale to ~2.5 s per run
  secs <- time_map(bits, N)                 # final timed run
  spd_rows[[as.character(bits)]] <- sprintf("R,%d,%.0f,%.6f,%.3f", bits, N, secs, secs * 1e9 / N)
  cat(sprintf("speed bits=%3d  N=%.0f  seconds=%.3f  ns/step=%.1f\n", bits, N, secs, secs * 1e9 / N))
}
write_csv("speed.csv", "language,bits,N,seconds,ns_per_step", unlist(spd_rows))

## ---------- 4. C++ comparison (if present) ----------
ex <- read.csv("errors.csv", stringsAsFactors = FALSE)
cpp <- ex[ex$language == "C++" & ex$bits == 256 & ex$step == 200, , drop = FALSE]
if (nrow(cpp) > 0) {
  rr <- ex[ex$language == "R" & ex$bits == 256 & ex$step == 200, , drop = FALSE]
  d <- abs(as.numeric(cpp$log10_abs_err[1]) - as.numeric(rr$log10_abs_err[1]))
  cat(sprintf("C++ vs R at step 200 (256 bits): log10-err C++=%.6f R=%.6f  diff=%.6f\n",
              cpp$log10_abs_err[1], rr$log10_abs_err[1], d))
} else {
  cat("No C++ rows found in errors.csv -> R vs C++ step-200 comparison skipped.\n")
}
cat("R benchmark done.\n")
