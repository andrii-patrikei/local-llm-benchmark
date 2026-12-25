import json
import time
from multiprocessing import Pool

import numpy as np


MAX_ITER = 1000
FULL_N = 2000
SMALL_N = 60


def count_simple(x, y):
    """Plain-loop escape count for one point. 0 means in the set."""
    zr = 0.0
    zi = 0.0
    for n in range(1, MAX_ITER + 1):
        # z = z^2 + c
        zr, zi = zr * zr - zi * zi + x, 2.0 * zr * zi + y
        if zr * zr + zi * zi > 4.0:
            return n
    return 0


def grid_simple(n):
    """Simple version: plain nested loops, no NumPy arithmetic."""
    out = [[0] * n for _ in range(n)]
    for i in range(n):
        y = 1.25 - 2.5 * i / (n - 1)
        for j in range(n):
            x = -2.0 + 2.5 * j / (n - 1)
            out[i][j] = count_simple(x, y)
    return out


def _compute_block(args):
    """Vectorised computation for rows [i0, i1) of an n x n grid.

    Returns (i0, counts) where counts is a uint16 array of shape (i1-i0, n).
    Only the still-unescaped points are carried through the iterations,
    so the arrays shrink rapidly.
    """
    i0, i1, n = args
    width = n
    counts = np.zeros((i1 - i0, width), dtype=np.uint16)
    xs = -2.0 + 2.5 * np.arange(width, dtype=np.float64) / (n - 1)
    ys = 1.25 - 2.5 * np.arange(i0, i1, dtype=np.float64) / (n - 1)

    # Flatten row-major; ids identify each point in `counts`.
    # Build coordinate arrays in row-major order.
    xr = np.tile(xs, i1 - i0)
    yr = np.repeat(ys, width)
    ids = np.arange((i1 - i0) * width, dtype=np.int64)
    zr = np.zeros(ids.shape, dtype=np.float64)
    zi = np.zeros(ids.shape, dtype=np.float64)

    for step in range(1, MAX_ITER + 1):
        new_r = zr * zr - zi * zi + xr
        new_i = 2.0 * zr * zi + yr
        escaped = (new_r * new_r + new_i * new_i) > 4.0
        if np.any(escaped):
            counts.flat[ids[escaped]] = step
        keep = ~escaped
        if not np.any(keep):
            break
        zr = new_r[keep]
        zi = new_i[keep]
        xr = xr[keep]
        yr = yr[keep]
        ids = ids[keep]
    return i0, counts


def grid_fast(n, rows=None):
    """Fast version for an n x n grid (sequential, single block)."""
    if rows is None:
        rows = [(0, n)]
    parts = [_compute_block((i0, i1, n)) for i0, i1 in rows]
    parts.sort(key=lambda p: p[0])
    return np.concatenate([p[1] for p in parts], axis=0)


def compute_full():
    """Compute the full 2000x2000 grid in row blocks with 4 workers.

    Only one block's float64 arrays exist in each worker at a time, and
    the main process writes each block as it arrives, so no 2000x2000
    floating-point / complex array is ever held.
    """
    block = 100
    tasks = [(i, min(i + block, FULL_N), FULL_N) for i in range(0, FULL_N, block)]
    start = time.perf_counter()
    zero_count = 0
    with Pool(processes=4) as pool:
        with open("counts.bin", "wb") as fh:
            for i0, counts in pool.imap(_compute_block, tasks):
                zero_count += int(np.count_nonzero(counts == 0))
                fh.write(counts.tobytes())
    seconds = time.perf_counter() - start
    area = (zero_count / (FULL_N * FULL_N)) * 6.25
    with open("results.json", "w") as fh:
        json.dump({"area": area, "seconds": seconds}, fh)
    print(f"area={area} seconds={seconds:.2f} zero={zero_count}")
    return area, seconds


def main():
    # Test: simple vs fast on the small grid.
    simple = grid_simple(SMALL_N)
    fast = grid_fast(SMALL_N)
    assert fast.shape == (SMALL_N, SMALL_N)
    assert np.array_equal(fast, np.array(simple, dtype=np.uint16)), \
        "simple and fast versions disagree on the small grid"
    print("small grid check passed")
    compute_full()


if __name__ == "__main__":
    main()
