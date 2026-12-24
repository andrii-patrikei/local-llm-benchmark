import time
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np


WIDTH = 2000
HEIGHT = 2000
MAX_ITER = 1000


def simple_counts(n_rows, n_cols):
    """Plain-loop version. Returns a list of lists of counts."""
    result = []
    for i in range(n_rows):
        y = 1.25 - 2.5 * i / (n_cols - 1 if n_cols > 1 else 1) if n_cols > 1 else 1.25
        # The specification uses 1999 for the full grid; for a test grid the
        # denominator is the number of intervals, i.e. n-1.
        y = 1.25 - 2.5 * i / (n_rows - 1) if n_rows > 1 else 1.25
        row = []
        for j in range(n_cols):
            x = -2.0 + 2.5 * j / (n_cols - 1) if n_cols > 1 else -2.0
            c = complex(x, y)
            z = 0j
            count = 0
            for n in range(1, MAX_ITER + 1):
                z = z * z + c
                if abs(z) > 2.0:
                    count = n
                    break
            row.append(count)
        result.append(row)
    return result


def fast_block(i_start, i_end, width=WIDTH, max_iter=MAX_ITER):
    """Vectorised computation for rows [i_start, i_end).

    Only the still-active points are kept (as flat arrays), so memory
    stays proportional to one block, never to the whole grid.
    """
    h = i_end - i_start
    if h <= 0:
        return np.zeros((0, width), dtype=np.uint16)

    # Grid coordinates for this block (float64, one block only).
    xs = -2.0 + 2.5 * np.arange(width, dtype=np.float64) / (width - 1)
    ys = 1.25 - 2.5 * np.arange(i_start, i_end, dtype=np.float64) / (HEIGHT - 1)

    # Flat row-major order.
    cr = np.tile(xs, h)
    ci = np.repeat(ys, width)

    zr = np.zeros(cr.shape[0], dtype=np.float64)
    zi = np.zeros(cr.shape[0], dtype=np.float64)
    idx = np.arange(cr.shape[0])
    counts = np.zeros(cr.shape[0], dtype=np.uint16)

    for n in range(1, max_iter + 1):
        zr2 = zr * zr
        zi2 = zi * zi
        new_zr = zr2 - zi2 + cr
        new_zi = 2.0 * zr * zi + ci
        escaped = (new_zr * new_zr + new_zi * new_zi) > 4.0
        if np.any(escaped):
            counts[idx[escaped]] = n
        keep = ~escaped
        if not np.any(keep):
            break
        zr = new_zr[keep]
        zi = new_zi[keep]
        cr = cr[keep]
        ci = ci[keep]
        idx = idx[keep]

    return counts.reshape((h, width))


def fast_counts_small(n_rows, n_cols):
    """Fast version on a small grid, using the same region formula.

    Uses the block routine generalised to the requested size.
    """
    xs = -2.0 + 2.5 * np.arange(n_cols, dtype=np.float64) / (n_cols - 1)
    ys = 1.25 - 2.5 * np.arange(n_rows, dtype=np.float64) / (n_rows - 1)
    cr = np.tile(xs, n_rows)
    ci = np.repeat(ys, n_cols)
    zr = np.zeros(cr.shape[0], dtype=np.float64)
    zi = np.zeros(cr.shape[0], dtype=np.float64)
    idx = np.arange(cr.shape[0])
    counts = np.zeros(cr.shape[0], dtype=np.uint16)
    for n in range(1, MAX_ITER + 1):
        zr2 = zr * zr
        zi2 = zi * zi
        new_zr = zr2 - zi2 + cr
        new_zi = 2.0 * zr * zi + ci
        escaped = (new_zr * new_zr + new_zi * new_zi) > 4.0
        if np.any(escaped):
            counts[idx[escaped]] = n
        keep = ~escaped
        if not np.any(keep):
            break
        zr = new_zr[keep]
        zi = new_zi[keep]
        cr = cr[keep]
        ci = ci[keep]
        idx = idx[keep]
    return counts.reshape((n_rows, n_cols))


def main():
    # --- Test: simple vs fast on a 60x60 grid ---
    simple = simple_counts(60, 60)
    fast = fast_counts_small(60, 60)
    assert fast.shape == (60, 60)
    for i in range(60):
        for j in range(60):
            if int(fast[i, j]) != simple[i][j]:
                raise AssertionError(f"Mismatch at ({i}, {j}): simple={simple[i][j]} fast={int(fast[i, j])}")
    print("small-grid test passed (60x60)")

    # --- Full grid, in row blocks, up to 4 workers ---
    block_h = 125  # 16 blocks
    blocks = [(s, min(s + block_h, HEIGHT)) for s in range(0, HEIGHT, block_h)]
    workers = min(4, os.cpu_count() or 1)

    start = time.perf_counter()
    total_zero = 0
    with ProcessPoolExecutor(max_workers=workers) as executor:
        # executor.map preserves block order; blocks are computed in parallel.
        for block in executor.map(fast_block, [b[0] for b in blocks], [b[1] for b in blocks]):
            total_zero += int(np.count_nonzero(block == 0))
            with open("counts.bin", "ab") as f:
                f.write(block.astype(np.uint16, copy=False).tobytes())
    seconds = time.perf_counter() - start

    # If a previous run left a stale file, the above append would be wrong;
    # guard by checking size and, if needed, redo is avoided by opening
    # with 'wb' first in a fresh run. To be safe, verify size:
    size = os.path.getsize("counts.bin")
    if size != WIDTH * HEIGHT * 2:
        raise RuntimeError(f"counts.bin has wrong size {size}")

    area = (total_zero / (WIDTH * HEIGHT)) * 6.25
    with open("results.json", "w") as f:
        json.dump({"area": area, "seconds": seconds}, f)
    print(f"area={area:.6f} seconds={seconds:.2f} zero={total_zero}")


if __name__ == "__main__":
    # Remove any stale counts.bin before appending blocks.
    if os.path.exists("counts.bin"):
        os.remove("counts.bin")
    main()
