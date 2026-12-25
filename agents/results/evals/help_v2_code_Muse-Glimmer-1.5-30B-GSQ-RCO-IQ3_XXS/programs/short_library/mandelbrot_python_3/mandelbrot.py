import json
import os
import time

import numpy as np


MAX_ITER = 1000
NROWS = 2000
NCOLS = 2000
BLOCK_ROWS = 50


def coords(nrows, ncols):
    """Coordinates of the grid: row 0 is y=1.25 (top)."""
    xs = -2.0 + 2.5 * np.arange(ncols, dtype=np.float64) / (ncols - 1)
    ys = 1.25 - 2.5 * np.arange(nrows, dtype=np.float64) / (nrows - 1)
    return xs, ys


def count_simple(x, y):
    """Plain-loop escape count for one point, in double precision."""
    c = complex(x, y)
    z = 0j
    for n in range(1, MAX_ITER + 1):
        z = z * z + c
        if abs(z) > 2.0:
            return n
    return 0


def compute_simple_grid(nrows, ncols):
    xs, ys = coords(nrows, ncols)
    grid = np.zeros((nrows, ncols), dtype=np.uint16)
    for i in range(nrows):
        y = float(ys[i])
        for j in range(ncols):
            grid[i, j] = count_simple(float(xs[j]), y)
    return grid


def compute_fast_block(i_start, i_end, ncols=NCOLS, total_rows=NROWS):
    """Fast vectorised computation for rows [i_start, i_end).

    Only this block is ever held as floating-point data; the active
    points are compacted after every iteration, so the arrays shrink
    rapidly as points escape.
    """
    nrows = i_end - i_start
    xs = -2.0 + 2.5 * np.arange(ncols, dtype=np.float64) / (ncols - 1)
    ys = 1.25 - 2.5 * np.arange(i_start, i_end, dtype=np.float64) / (total_rows - 1)
    # Active c values, flattened in row-major order.
    cr = np.tile(xs, nrows)
    ci = np.repeat(ys, ncols)
    idx = np.arange(nrows * ncols, dtype=np.int32)
    counts = np.zeros((nrows, ncols), dtype=np.uint16)

    zr = np.zeros_like(cr)
    zi = np.zeros_like(ci)

    for n in range(1, MAX_ITER + 1):
        zr_sq = zr * zr
        zi_sq = zi * zi
        new_zr = zr_sq - zi_sq + cr
        new_zi = 2.0 * (zr * zi) + ci
        escaped = (new_zr * new_zr + new_zi * new_zi) > 4.0
        if np.any(escaped):
            counts.flat[idx[escaped]] = n
            keep = ~escaped
            if not np.any(keep):
                break
            cr = cr[keep]
            ci = ci[keep]
            idx = idx[keep]
            zr = new_zr[keep]
            zi = new_zi[keep]
        else:
            zr = new_zr
            zi = new_zi
    return counts


def _block_task(args):
    return compute_fast_block(args[0], args[1])


def main():
    # 1. Simple version, tested on a small grid.
    small_simple = compute_simple_grid(60, 60)
    # Fast version on the same small grid, block by block.
    small_fast = np.vstack([
        compute_fast_block(s, min(s + 10, 60), ncols=60, total_rows=60)
        for s in range(0, 60, 10)
    ])
    if not np.array_equal(small_simple, small_fast):
        raise SystemExit("simple and fast versions disagree on the 60x60 grid")

    # 2. Full grid with the fast version, in blocks, up to 4 workers.
    ranges = [(s, min(s + BLOCK_ROWS, NROWS))
              for s in range(0, NROWS, BLOCK_ROWS)]
    start = time.perf_counter()
    zero_count = 0
    try:
        from multiprocessing import Pool
        with Pool(processes=4) as pool:
            # imap preserves row order; each block is written as it arrives.
            with open("counts.bin", "wb") as fh:
                for block in pool.imap(_block_task, ranges, chunksize=1):
                    zero_count += int(np.count_nonzero(block == 0))
                    fh.write(block.astype('<u2', copy=False).tobytes())
    except Exception:
        # Fallback: sequential, still block by block.
        with open("counts.bin", "wb") as fh:
            for s, e in ranges:
                block = compute_fast_block(s, e)
                zero_count += int(np.count_nonzero(block == 0))
                fh.write(block.astype('<u2', copy=False).tobytes())
    seconds = time.perf_counter() - start

    area = (zero_count / (NROWS * NCOLS)) * 6.25
    with open("results.json", "w") as fh:
        json.dump({"area": area, "seconds": seconds}, fh)
    print(f"area={area:.6f} seconds={seconds:.2f} zero={zero_count}")


if __name__ == "__main__":
    main()
