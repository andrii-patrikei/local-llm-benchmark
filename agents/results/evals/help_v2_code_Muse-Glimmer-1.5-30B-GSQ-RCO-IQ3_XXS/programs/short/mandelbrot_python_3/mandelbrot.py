import time
import json
import os
import numpy as np
from multiprocessing import Pool

MAX_ITER = 1000
FULL_ROWS = 2000
FULL_COLS = 2000


def simple_count(x, y):
    zx = 0.0
    zy = 0.0
    for n in range(1, MAX_ITER + 1):
        # z = z^2 + c, using old zx, zy
        new_zx = zx * zx - zy * zy + x
        new_zy = 2.0 * zx * zy + y
        zx, zy = new_zx, new_zy
        if zx * zx + zy * zy > 4.0:
            return n
    return 0


def simple_grid(n_rows, n_cols):
    counts = np.zeros((n_rows, n_cols), dtype=np.uint16)
    for i in range(n_rows):
        y = 1.25 - 2.5 * i / (n_rows - 1)
        for j in range(n_cols):
            x = -2.0 + 2.5 * j / (n_cols - 1)
            counts[i, j] = simple_count(x, y)
    return counts


def fast_block(i0, i1, n_rows=FULL_ROWS, n_cols=FULL_COLS):
    """Compute counts for rows [i0, i1) of the region. Only one block
    (float arrays) is alive at a time, apart from its uint16 result."""
    h = i1 - i0
    xs = -2.0 + 2.5 * np.arange(n_cols, dtype=np.float64) / (n_cols - 1)
    ys = 1.25 - 2.5 * np.arange(i0, i1, dtype=np.float64) / (n_rows - 1)
    # cx, cy for all points in the block, then compacted as points escape.
    cx = np.tile(xs, (h, 1)).ravel()
    cy = np.repeat(ys, n_cols)
    zx = np.zeros(cx.shape[0], dtype=np.float64)
    zy = np.zeros(cx.shape[0], dtype=np.float64)
    idx = np.arange(cx.shape[0], dtype=np.int64)
    counts = np.zeros((h, n_cols), dtype=np.uint16)
    flat_counts = counts.ravel()
    for n in range(1, MAX_ITER + 1):
        # z = z^2 + c
        zx2 = zx * zx
        zy2 = zy * zy
        new_zx = zx2 - zy2 + cx
        new_zy = 2.0 * zx * zy + cy
        escaped = (new_zx * new_zx + new_zy * new_zy) > 4.0
        if np.any(escaped):
            flat_counts[idx[escaped]] = n
            keep = ~escaped
            if not np.any(keep):
                break
            zx = new_zx[keep]
            zy = new_zy[keep]
            cx = cx[keep]
            cy = cy[keep]
            idx = idx[keep]
        else:
            zx, zy = new_zx, new_zy
    return counts


def fast_grid(n_rows, n_cols):
    return fast_block(0, n_rows, n_rows, n_cols)


def main():
    # Test simple vs fast on a small 60x60 grid of the same region.
    simple = simple_grid(60, 60)
    fast = fast_grid(60, 60)
    assert np.array_equal(simple, fast), "simple and fast grids differ on 60x60"
    print("60x60 simple/fast agree")

    # Full grid, in blocks. Use a worker pool with up to 4 processes.
    block_rows = 50
    tasks = [(i0, min(i0 + block_rows, FULL_ROWS)) for i0 in range(0, FULL_ROWS, block_rows)]
    start = time.perf_counter()
    try:
        with Pool(processes=4) as pool:
            async_results = [pool.apply_async(fast_block, (i0, i1)) for i0, i1 in tasks]
            results = [r.get() for r in async_results]
    except Exception:
        results = [fast_block(i0, i1) for i0, i1 in tasks]
    seconds = time.perf_counter() - start

    zero_count = 0
    with open("counts.bin", "wb") as f:
        for block in results:
            zero_count += int(np.count_nonzero(block == 0))
            f.write(block.tobytes(order="C"))
    area = (zero_count / (FULL_ROWS * FULL_COLS)) * 6.25
    with open("results.json", "w") as f:
        json.dump({"area": area, "seconds": seconds}, f)
    print(f"full grid: area={area}, seconds={seconds}")


if __name__ == "__main__":
    main()
