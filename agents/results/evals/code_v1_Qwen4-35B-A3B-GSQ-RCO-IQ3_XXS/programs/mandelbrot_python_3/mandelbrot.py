#!/usr/bin/env python3
"""Mandelbrot set escape counts.

Grid: 2000 rows i, 2000 columns j.
    x = -2 + 2.5 * j / 1999        (real part)
    y =  1.25 - 2.5 * i / 1999     (imaginary part, row 0 is the top)

Count of a point: z = 0, then z = z^2 + c repeated.  The count is the first
step number n (1..1000) with |z| > 2.  If that never happens the point belongs
to the set and its count is 0.

Two versions:
  * simple_counts()  - plain Python loops (used on a 60 x 60 test grid)
  * fast_counts()    - vectorised NumPy over a block of rows, run on up to 4
                       threads, one block of rows at a time (little memory).

Both use exactly the same double-precision arithmetic:
    zr' = zr*zr - zi*zi + x
    zi' = 2*zr*zi + y
    escape test: zr*zr + zi*zi > 4      (same as |z| > 2)

Outputs: counts.bin (2000*2000 uint16 little endian) and results.json.
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

N = 2000                 # rows and columns of the full grid
MAX_ITER = 1000          # maximum number of steps
STEP = 2.5 / 1999.0      # grid spacing of the full grid
CELL_AREA = 6.25         # area of the whole picture: 2.5 * 2.5
BLOCK_ROWS = 125         # rows handled at once (keeps the memory small)
N_THREADS = 4


def x_of(j):
    """Real part of the point in column j."""
    return -2.0 + STEP * j


def y_of(i):
    """Imaginary part of the point in row i."""
    return 1.25 - STEP * i


def simple_counts(nrows=60, ncols=60, max_iter=MAX_ITER):
    """Slow reference version: plain Python loops, nrows x ncols points of the
    same region [-2, 0.5] x [-1.25, 1.25]."""
    sx = 2.5 / (ncols - 1)
    sy = 2.5 / (nrows - 1)
    out = np.zeros((nrows, ncols), dtype=np.uint16)
    for i in range(nrows):
        y = 1.25 - sy * i
        for j in range(ncols):
            x = -2.0 + sx * j
            zr = 0.0
            zi = 0.0
            n = 0
            for k in range(1, max_iter + 1):
                zr, zi = zr * zr - zi * zi + x, 2.0 * zr * zi + y
                if zr * zr + zi * zi > 4.0:
                    n = k
                    break
            out[i, j] = n
    return out


def fast_counts(yrows, xrow=None, max_iter=MAX_ITER):
    """Fast version for one block of rows.

    xrow : 1-D array of the real parts (all columns), default the full grid.
    yrows: 1-D array of the imaginary parts, one per row of the block.
    Returns a (len(yrows), len(xrow)) uint16 array of counts.

    Only the points that have not escaped yet are kept, so the arrays shrink
    quickly; the arithmetic is the same as in simple_counts().
    """
    if xrow is None:
        xrow = -2.0 + STEP * np.arange(N)
    nrows = yrows.size
    ncols = xrow.size
    counts = np.zeros(nrows * ncols, dtype=np.uint16)
    X = np.tile(xrow, nrows)          # real part of c, flat
    Y = np.repeat(yrows, ncols)       # imaginary part of c, flat
    Zr = np.zeros(X.size)             # real part of z
    Zi = np.zeros(X.size)             # imaginary part of z
    idx = np.arange(X.size)           # position in the flat count array
    for k in range(1, max_iter + 1):
        nr = Zr * Zr
        nr -= Zi * Zi
        nr += X
        ni = Zr * Zi
        ni *= 2.0
        ni += Y
        mag = nr * nr
        mag += ni * ni
        escaped = mag > 4.0
        if escaped.any():
            counts[idx[escaped]] = k
            keep = ~escaped
            X = X[keep]
            Y = Y[keep]
            Zr = nr[keep]
            Zi = ni[keep]
            idx = idx[keep]
            if idx.size == 0:
                break
        else:
            Zr = nr
            Zi = ni
    return counts.reshape(nrows, ncols)


def _block(job):
    """Compute the counts of the rows [start, start + n) and return bytes."""
    start, nrows = job
    return start, fast_counts(1.25 - STEP * np.arange(start, start + nrows)).tobytes()


def fast_full_grid(n_threads=N_THREADS, block_rows=BLOCK_ROWS):
    """Full 2000 x 2000 grid with the fast version, on up to n_threads threads.
    Returns the counts as a uint16 array (N, N)."""
    jobs = [(start, min(block_rows, N - start)) for start in range(0, N, block_rows)]
    counts = np.empty((N, N), dtype=np.uint16)
    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        for start, data in pool.map(_block, jobs):
            nrows = len(data) // (2 * N)          # uint16 -> 2 bytes
            counts[start:start + nrows] = np.frombuffer(data, dtype="<u2").reshape(nrows, N)
    return counts


def main():
    t_start = time.perf_counter()

    # ---- 1. test the two versions on a small grid (60 x 60) -----------------
    small = 60
    sx = 2.5 / (small - 1)
    ref = simple_counts(small, small)
    quick = fast_counts(1.25 - sx * np.arange(small), -2.0 + sx * np.arange(small))
    if not np.array_equal(ref, quick):
        bad = np.argwhere(ref != quick)[:5]
        raise SystemExit("simple and fast versions disagree at %s" % bad.tolist())
    print("60 x 60 test grid: simple and fast agree "
          "(%d points in the set, max count %d)"
          % (int((ref == 0).sum()), int(ref.max())))

    # ---- 2. full grid with the fast version ---------------------------------
    t0 = time.perf_counter()
    counts = fast_full_grid()
    seconds = time.perf_counter() - t0

    # ---- 3. write the results -----------------------------------------------
    counts.astype("<u2").tofile("counts.bin")
    inside = int(np.count_nonzero(counts == 0))
    area = inside / float(N * N) * CELL_AREA
    with open("results.json", "w") as fh:
        json.dump({"area": area, "seconds": seconds}, fh)
    print("full grid done in %.2f s, %d points in the set, area = %.4f"
          % (seconds, inside, area))
    print("counts.bin: %d bytes" % os.path.getsize("counts.bin"))


if __name__ == "__main__":
    main()