import json
import time
import numpy as np


MAX_ITER = 1000
NROWS = 2000
NCOLS = 2000
BLOCK_ROWS = 200


def simple_counts(nrows, ncols, max_iter=MAX_ITER):
    """Plain loops (no NumPy arithmetic in the iteration)."""
    counts = np.zeros((nrows, ncols), dtype=np.uint16)
    for i in range(nrows):
        y = 1.25 - 2.5 * i / (nrows - 1) if nrows > 1 else 1.25
        for j in range(ncols):
            x = -2.0 + 2.5 * j / (ncols - 1) if ncols > 1 else -2.0
            zx = 0.0
            zy = 0.0
            n = 0
            for step in range(1, max_iter + 1):
                # z = z^2 + c
                new_zx = zx * zx - zy * zy + x
                zy = 2.0 * zx * zy + y
                zx = new_zx
                if zx * zx + zy * zy > 4.0:
                    n = step
                    break
            counts[i, j] = n
    return counts


def fast_counts(nrows, ncols, max_iter=MAX_ITER, block_rows=BLOCK_ROWS):
    """Sequential vectorised version (used for the small-grid test)."""
    out = np.zeros((nrows, ncols), dtype=np.uint16)
    # Each block uses the general (nrows, ncols) region formula.
    for start in range(0, nrows, block_rows):
        br = min(block_rows, nrows - start)
        out[start:start + br] = _compute_block_general(start, br, nrows, ncols, max_iter)
    return out


def _compute_block_general(row_start, block_rows, nrows, ncols, max_iter):
    js = np.arange(ncols, dtype=np.float64)
    cx_all = -2.0 + 2.5 * js / (ncols - 1) if ncols > 1 else np.full(ncols, -2.0)
    rows = np.arange(row_start, row_start + block_rows)
    cy_vals = 1.25 - 2.5 * rows / (nrows - 1) if nrows > 1 else np.full(block_rows, 1.25)
    cx = np.tile(cx_all, block_rows)
    cy = np.repeat(cy_vals, ncols)
    zx = np.zeros_like(cx)
    zy = np.zeros_like(cy)
    counts = np.zeros(block_rows * ncols, dtype=np.uint16)
    active_idx = np.arange(block_rows * ncols)
    for step in range(1, max_iter + 1):
        x2 = zx * zx
        y2 = zy * zy
        new_zx = x2 - y2 + cx
        zy = 2.0 * zx * zy + cy
        zx = new_zx
        escaped = zx * zx + zy * zy > 4.0
        if np.any(escaped):
            counts[active_idx[escaped]] = step
            keep = ~escaped
            if not np.any(keep):
                break
            active_idx = active_idx[keep]
            cx = cx[keep]
            cy = cy[keep]
            zx = zx[keep]
            zy = zy[keep]
    return counts.reshape(block_rows, ncols)


def _block_task(args):
    start, br = args
    return (start, _compute_block_general(start, br, NROWS, NCOLS, MAX_ITER))


def compute_full_fast():
    tasks = [(s, min(BLOCK_ROWS, NROWS - s)) for s in range(0, NROWS, BLOCK_ROWS)]
    start_t = time.perf_counter()
    try:
        from multiprocessing import Pool
        with Pool(processes=4) as pool:
            results = pool.map(_block_task, tasks)
    except Exception:
        results = [_block_task(t) for t in tasks]
    elapsed = time.perf_counter() - start_t
    # Write counts.bin block by block, never holding the full grid as
    # float/complex (only uint16 blocks, assembled one at a time via file).
    with open("counts.bin", "wb") as f:
        for start, block in sorted(results, key=lambda r: r[0]):
            f.write(block.astype('<u2', copy=False).tobytes())
    # area: count zeros. Recompute from blocks without keeping all floats.
    zero_count = 0
    total = 0
    for _, block in results:
        zero_count += int(np.count_nonzero(block == 0))
        total += block.size
    area = (zero_count / total) * 6.25
    return area, elapsed


def main():
    # Test simple vs fast on a small grid
    small = simple_counts(60, 60)
    fast_small = fast_counts(60, 60)
    assert np.array_equal(small, fast_small), "simple and fast disagree on 60x60"
    print("60x60 simple == fast OK")

    area, seconds = compute_full_fast()
    print(f"area={area} seconds={seconds}")
    with open("results.json", "w") as f:
        json.dump({"area": float(area), "seconds": float(seconds)}, f)


if __name__ == "__main__":
    main()
