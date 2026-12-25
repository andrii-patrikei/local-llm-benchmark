import json
import os
import time

import numpy as np

MAX_ITER = 1000
FULL_ROWS = 2000
FULL_COLS = 2000


def simple_counts(nrows, ncols, max_iter=MAX_ITER):
    """Plain-loop version. Returns uint16 array (nrows, ncols)."""
    out = np.zeros((nrows, ncols), dtype=np.uint16)
    for i in range(nrows):
        y = 1.25 - 2.5 * i / (nrows - 1) if nrows > 1 else 1.25
        for j in range(ncols):
            x = -2.0 + 2.5 * j / (ncols - 1) if ncols > 1 else -2.0
            zr = 0.0
            zi = 0.0
            count = 0
            for n in range(1, max_iter + 1):
                zr, zi = zr * zr - zi * zi + x, 2.0 * zr * zi + y
                if zr * zr + zi * zi > 4.0:
                    count = n
                    break
            out[i, j] = count
    return out


def fast_counts_block(row_start, nrows_block, ncols, max_iter=MAX_ITER):
    """Vectorised active-set version for a block of rows.

    Only points that have not escaped yet are kept in compact float64
    arrays, so the work shrinks rapidly. Returns uint16 array.
    """
    # Coordinates for this block.
    rows = np.arange(row_start, row_start + nrows_block, dtype=np.float64)
    cols = np.arange(ncols, dtype=np.float64)
    # y for rows, x for cols.
    ys = 1.25 - 2.5 * rows / (FULL_ROWS - 1) if nrows_block and row_start + nrows_block <= FULL_ROWS else None
    # For the small-grid test we need the grid size, not FULL_ROWS.
    # This function is called with a global _grid_rows when needed;
    # see fast_counts below. Default behaviour uses FULL_ROWS.
    grid_rows = globals().get("_grid_rows", FULL_ROWS)
    ys = 1.25 - 2.5 * rows / (grid_rows - 1) if grid_rows > 1 else np.full(rows.shape, 1.25)
    xs = -2.0 + 2.5 * cols / (ncols - 1) if ncols > 1 else np.full(cols.shape, -2.0)

    # Flattened active arrays.
    cx = np.tile(xs, nrows_block)
    cy = np.repeat(ys, ncols)
    zr = np.zeros(cx.shape, dtype=np.float64)
    zi = np.zeros(cx.shape, dtype=np.float64)
    idx = np.arange(cx.size)  # flat position in block
    out = np.zeros((nrows_block, ncols), dtype=np.uint16)

    for n in range(1, max_iter + 1):
        if idx.size == 0:
            break
        # z = z^2 + c, using old zr/zi for both components.
        zi_new = 2.0 * zr * zi + cy
        zr_new = zr * zr - zi * zi + cx
        r2 = zr_new * zr_new + zi_new * zi_new
        escaped = r2 > 4.0
        if np.any(escaped):
            out.flat[idx[escaped]] = n
            keep = ~escaped
            if not np.all(keep):
                cx = cx[keep]
                cy = cy[keep]
                zr = zr_new[keep]
                zi = zi_new[keep]
                idx = idx[keep]
            else:
                zr = zr_new
                zi = zi_new
        else:
            zr = zr_new
            zi = zi_new
    return out


def fast_counts(nrows, ncols, max_iter=MAX_ITER):
    """Single-threaded fast version for an arbitrary grid."""
    global _grid_rows
    _grid_rows = nrows
    try:
        return fast_counts_block(0, nrows, ncols, max_iter)
    finally:
        _grid_rows = FULL_ROWS


def _worker(args):
    row_start, nrows_block, ncols = args
    # Workers compute full-grid rows, so grid_rows is FULL_ROWS.
    return (row_start, fast_counts_block(row_start, nrows_block, ncols))


def main():
    # 1) Simple vs fast on a small grid.
    small_simple = simple_counts(60, 60)
    small_fast = fast_counts(60, 60)
    if not np.array_equal(small_simple, small_fast):
        raise SystemExit("simple and fast versions disagree on 60x60 grid")
    print("60x60 simple/fast agree")

    # 2) Full grid, fast, in blocks, using symmetry y -> -y.
    # Row i and row 1999-i have y and -y, hence identical counts.
    # Compute only the first 1000 rows, then mirror.
    half_rows = FULL_ROWS // 2
    block_rows = 25
    chunks = [(r, min(block_rows, half_rows - r), FULL_COLS)
              for r in range(0, half_rows, block_rows)]

    start = time.perf_counter()
    # Up to 4 threads (processes).
    n_workers = min(4, os.cpu_count() or 1)
    if n_workers > 1:
        from multiprocessing import Pool
        with Pool(n_workers) as pool:
            results = pool.map(_worker, chunks)
    else:
        results = [_worker(c) for c in chunks]

    half = np.zeros((half_rows, FULL_COLS), dtype=np.uint16)
    for row_start, block in results:
        half[row_start:row_start + block.shape[0]] = block

    # Mirror into the second half (uint16 only, no float/complex full grid).
    # half is 1000x2000 uint16 = 4 MB.
    elapsed = time.perf_counter() - start

    # Area from the half (symmetry doubles the zero count).
    zeros_half = int(np.count_nonzero(half == 0))
    area = (2.0 * zeros_half / (FULL_ROWS * FULL_COLS)) * 6.25

    with open("counts.bin", "wb") as f:
        f.write(half.tobytes())
        # Rows 1000..1999 are half[999], half[998], ..., half[0].
        for r in range(half_rows - 1, -1, -1):
            f.write(half[r].tobytes())

    with open("results.json", "w") as f:
        json.dump({"area": area, "seconds": elapsed}, f)

    print(f"area={area} seconds={elapsed}")


if __name__ == "__main__":
    main()
