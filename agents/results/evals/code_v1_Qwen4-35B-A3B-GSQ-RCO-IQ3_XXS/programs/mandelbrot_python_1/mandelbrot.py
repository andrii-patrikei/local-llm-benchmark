#!/usr/bin/env python3
"""Mandelbrot set escape counts.

Grid: 2000 x 2000,  c = x + i*y with
    x = -2 + 2.5 * j / 1999        (column j, 0..1999)
    y = 1.25 - 2.5 * i / 1999      (row i, 0..1999, row 0 = top)
Count of a point: number n (1..1000) of the first step z -> z*z + c after
which |z| > 2; 0 when the point never escapes (it belongs to the set).

Two versions:
  * simple_counts() - plain Python loops (reference, small grids)
  * fast_counts()   - vectorised NumPy, row blocks, up to 4 threads
Both are compared on a 60 x 60 grid before the full run.

Outputs: counts.bin (uint16, little endian, row 0 first) and results.json.
"""

import json
import time

import numpy as np

N_ROWS = 2000
N_COLS = 2000
MAX_ITER = 1000
BLOCK_ROWS = 250          # rows per block (keeps RAM small)
THREADS = 4               # at most 4 worker threads
SMALL = 60                # size of the test grid


# ---------------------------------------------------------------- axes
def x_axis(n):
    return -2.0 + 2.5 * np.arange(n, dtype=np.float64) / (n - 1)


def y_axis(n):
    return 1.25 - 2.5 * np.arange(n, dtype=np.float64) / (n - 1)


# ------------------------------------------------- simple reference
def simple_counts(nrows, ncol, max_iter=MAX_ITER):
    """Plain loops, double precision. Returns an (nrows, ncol) uint16 array."""
    out = np.zeros((nrows, ncol), dtype=np.uint16)
    for i in range(nrows):
        y = 1.25 - 2.5 * i / (nrows - 1)
        for j in range(ncol):
            x = -2.0 + 2.5 * j / (ncol - 1)
            zr = 0.0
            zi = 0.0
            cnt = 0
            for n in range(1, max_iter + 1):
                zr, zi = zr * zr - zi * zi + x, 2.0 * zr * zi + y
                if zr * zr + zi * zi > 4.0:
                    cnt = n
                    break
            out[i, j] = cnt
    return out


# ------------------------------------------------------ fast version
def fast_counts_block(ys, xs, max_iter=MAX_ITER):
    """Counts for the rows ys (1-D) and columns xs (1-D). Row major order."""
    nr = ys.size
    nc = xs.size
    m = nr * nc
    CX = np.tile(xs, nr)              # x of every point
    CY = np.repeat(ys, nc)            # y of every point
    ZR = np.zeros(m)                  # real part of z, active points only
    ZI = np.zeros(m)                  # imaginary part of z
    IDX = np.arange(m, dtype=np.intp)  # position of each active point in block
    local = np.zeros(m, dtype=np.uint16)
    tmp1 = np.empty(m)
    tmp2 = np.empty(m)
    NR = np.empty(m)
    NI = np.empty(m)

    n = 0
    while n < max_iter and m:
        n += 1
        t1 = tmp1[:m]
        t2 = tmp2[:m]
        nr_ = NR[:m]
        ni_ = NI[:m]
        # z -> z*z + c   (only for the points that are still active)
        np.multiply(ZR, ZR, out=t1)
        np.multiply(ZI, ZI, out=t2)
        np.subtract(t1, t2, out=nr_)
        np.add(nr_, CX, out=nr_)
        np.multiply(ZR, ZI, out=t1)
        t1 *= 2.0
        np.add(t1, CY, out=ni_)
        ZR[:] = nr_
        ZI[:] = ni_
        # |z| > 2 ?
        np.multiply(nr_, nr_, out=t1)
        np.multiply(ni_, ni_, out=t2)
        np.add(t1, t2, out=t1)
        esc = t1 > 4.0
        if esc.any():
            ei = np.flatnonzero(esc)
            local[IDX[ei]] = n
            ZR = ZR[~esc]
            ZI = ZI[~esc]
            CX = CX[~esc]
            CY = CY[~esc]
            IDX = IDX[~esc]
            m = IDX.size
    return local


def fast_counts(nrows=N_ROWS, ncol=N_COLS, block_rows=BLOCK_ROWS, threads=THREADS):
    """Full grid (or a sub-grid of the same region) with the fast version."""
    xs = x_axis(ncol)
    ys = y_axis(nrows)
    counts = np.empty((nrows, ncol), dtype=np.uint16)
    starts = list(range(0, nrows, block_rows))

    def work(i0):
        i1 = min(i0 + block_rows, nrows)
        counts[i0:i1] = fast_counts_block(ys[i0:i1], xs).reshape(i1 - i0, ncol)

    if threads > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=threads) as pool:
            list(pool.map(work, starts))
    else:
        for i0 in starts:
            work(i0)
    return counts


# ----------------------------------------------------------- checks
def self_test():
    """The simple and the fast version must agree on the small grid."""
    a = simple_counts(SMALL, SMALL)
    b = fast_counts(SMALL, SMALL, block_rows=SMALL, threads=1)
    if not np.array_equal(a, b):
        bad = int(np.count_nonzero(a != b))
        raise RuntimeError("simple and fast versions differ in %d of %d points"
                           % (bad, a.size))
    # extra check: random points of the full region, plain loops
    rng = np.random.default_rng(12345)
    n = 400
    ii = rng.integers(0, N_ROWS, n)
    jj = rng.integers(0, N_COLS, n)
    xs = x_axis(N_COLS)
    ys = y_axis(N_ROWS)
    # ys[ii] x xs[jj] is a grid of n x n points; the k-th sample point is on
    # its diagonal, i.e. flat index k*n + k.
    fast = fast_counts_block(ys[ii], xs[jj]).reshape(n, n)
    for k in range(n):
        x = float(xs[jj[k]])
        y = float(ys[ii[k]])
        zr = zi = 0.0
        cnt = 0
        for step in range(1, MAX_ITER + 1):
            zr, zi = zr * zr - zi * zi + x, 2.0 * zr * zi + y
            if zr * zr + zi * zi > 4.0:
                cnt = step
                break
        if cnt != fast[k, k]:
            raise RuntimeError("fast version wrong for point (%d,%d): %d vs %d"
                               % (ii[k], jj[k], cnt, fast[k, k]))
    return int((a == 0).sum())


def main():
    t_start = time.time()
    n_zero_small = self_test()
    print("self test OK: %d/%d points of the %dx%d grid are in the set"
          % (n_zero_small, SMALL * SMALL, SMALL, SMALL))

    t0 = time.time()
    counts = fast_counts()
    seconds = time.time() - t0
    print("fast full grid: %.2f s" % seconds)

    if counts.shape != (N_ROWS, N_COLS) or counts.dtype != np.uint16:
        raise RuntimeError("bad counts array")

    with open("counts.bin", "wb") as fh:
        counts.astype("<u2", copy=False).tofile(fh)  # little endian, row 0 first

    area = float(np.count_nonzero(counts == 0)) * 6.25 / counts.size
    with open("results.json", "w") as fh:
        json.dump({"area": area, "seconds": seconds}, fh)
    print("area = %.6f, seconds = %.2f" % (area, seconds))
    print("total %.2f s" % (time.time() - t_start))


if __name__ == "__main__":
    main()