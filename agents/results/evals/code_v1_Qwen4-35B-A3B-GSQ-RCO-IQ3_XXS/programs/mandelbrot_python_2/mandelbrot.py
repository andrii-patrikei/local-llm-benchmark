#!/usr/bin/env python3
"""Mandelbrot set counts: a plain-loop version and a fast NumPy version.

Grid (double precision):
    N = 2000 rows i, 2000 columns j, both from 0
    x = -2 + 2.5 * j / 1999
    y = 1.25 - 2.5 * i / 1999        (row 0 is the top, y = 1.25)

Count of a point: z = 0, then z = z^2 + c repeatedly.  The count is the first
step number n (1 .. 1000) after which |z| > 2; if that never happens the point
is in the set and its count is 0.

Files written:
    counts.bin    4,000,000 counts as uint16 little endian, row 0 first
    results.json  {"area": ..., "seconds": ...}
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

N = 2000              # rows and columns of the full grid
DENOM = 1999          # the grids run over j/i = 0 .. 1999
MAX_ITER = 1000
SPAN = 2.5            # the window is 2.5 wide in both directions
X_MIN = -2.0
Y_TOP = 1.25
GRID_AREA = SPAN * SPAN          # 6.25 = area of the whole window
THREADS = 4                      # at most 4 threads
BLOCK_ROWS = 125                 # rows per work block (small RAM use)


# --------------------------------------------------------------------------
# simple version: plain Python loops
# --------------------------------------------------------------------------
def count_point(x, y, max_iter=MAX_ITER):
    """Count of a single point, plain floats only."""
    zr = 0.0
    zi = 0.0
    for n in range(1, max_iter + 1):
        zr, zi = zr * zr - zi * zi + x, 2.0 * zr * zi + y
        if zr * zr + zi * zi > 4.0:      # |z| > 2
            return n
    return 0                            # never escapes -> in the set


def simple_grid(rows, cols, max_iter=MAX_ITER):
    """Same region, same formulas, plain loops: list of lists."""
    grid = []
    for i in range(rows):
        y = Y_TOP - SPAN * i / (rows - 1)
        line = []
        for j in range(cols):
            x = X_MIN + SPAN * j / (cols - 1)
            line.append(count_point(x, y, max_iter))
        grid.append(line)
    return grid


# --------------------------------------------------------------------------
# fast version: blocked, vectorised NumPy, up to 4 threads
# --------------------------------------------------------------------------
def count_block(cr, ci, max_iter=MAX_ITER):
    """Counts for one block of rows.  cr, ci are 2-D float64 arrays of the
    real and imaginary parts of c.  Returns a uint16 block of the same shape.

    Only the points that have not escaped yet are kept, so the arrays shrink
    quickly and no point ever overflows to inf/nan.  The arithmetic is exactly
    the arithmetic of count_point(), so the results are identical.
    """
    rows, cols = cr.shape
    out = np.zeros(rows * cols, dtype=np.uint16)
    idx = np.arange(rows * cols)
    zr = cr.reshape(-1).copy()          # after step 1 z == c
    zi = ci.reshape(-1).copy()
    crf = cr.reshape(-1)
    cif = ci.reshape(-1)

    for n in range(1, max_iter + 1):
        escaped = (zr * zr + zi * zi) > 4.0
        if escaped.any():
            out[idx[escaped]] = n
            if escaped.all():
                break
            keep = ~escaped
            idx = idx[keep]
            zr = zr[keep]
            zi = zi[keep]
            crf = crf[keep]
            cif = cif[keep]
        if n == max_iter:
            break
        nzr = zr * zr - zi * zi + crf
        zi = 2.0 * zr * zi + cif
        zr = nzr
    return out.reshape(rows, cols)


def _worker(i0, nrows, xs, max_iter, denom):
    """Build the c block of rows i0 .. i0+nrows-1 and count it."""
    ys = Y_TOP - SPAN * np.arange(i0, i0 + nrows, dtype=np.float64) / denom
    cr = np.empty((nrows, xs.size), dtype=np.float64)
    ci = np.empty((nrows, xs.size), dtype=np.float64)
    cr[:] = xs
    ci[:] = ys[:, None]
    return count_block(cr, ci, max_iter)


def fast_grid(rows=N, cols=N, max_iter=MAX_ITER, threads=THREADS,
              block_rows=BLOCK_ROWS, denom=DENOM):
    """Full (or partial) grid with the fast version, row blocks in parallel.

    denom is the divisor of the grid indices (1999 for the full grid, rows-1
    and cols-1 for a smaller test grid over the very same region).
    """
    xs = X_MIN + SPAN * np.arange(cols, dtype=np.float64) / denom
    out = np.zeros((rows, cols), dtype=np.uint16)
    starts = list(range(0, rows, block_rows))
    with ThreadPoolExecutor(max_workers=threads) as pool:
        futures = [pool.submit(_worker, i0, min(block_rows, rows - i0),
                               xs, max_iter, denom) for i0 in starts]
        for fut, i0 in zip(futures, starts):
            k = min(block_rows, rows - i0)
            out[i0:i0 + k] = fut.result()
    return out


# --------------------------------------------------------------------------
def main():
    # 1) small grid: the plain-loop version and the fast version must agree
    small = simple_grid(60, 60)
    small_fast = fast_grid(rows=60, cols=60, block_rows=60, threads=1,
                           denom=59)
    same = all(small[i][j] == int(small_fast[i, j])
               for i in range(60) for j in range(60))
    blocked = fast_grid(rows=60, cols=60, block_rows=17, threads=THREADS,
                        denom=59)
    same = same and bool(np.array_equal(np.asarray(small, dtype=np.uint16),
                                         blocked))
    print("60x60 simple vs fast: %s" % ("identical" if same else "DIFFERENT"))
    if not same:
        raise SystemExit("simple and fast versions disagree")

    # 2) full grid with the fast version, timed
    t0 = time.perf_counter()
    counts = fast_grid()
    seconds = time.perf_counter() - t0

    counts.astype('<u2', copy=False).tofile('counts.bin')

    in_set = int(np.count_nonzero(counts == 0))
    area = in_set / float(N * N) * GRID_AREA
    with open('results.json', 'w') as fh:
        json.dump({'area': area, 'seconds': seconds}, fh)
        fh.write('\n')

    print("full grid %dx%d in %.2f s, in-set points %d, area %.4f"
          % (N, N, seconds, in_set, area))


if __name__ == '__main__':
    main()
