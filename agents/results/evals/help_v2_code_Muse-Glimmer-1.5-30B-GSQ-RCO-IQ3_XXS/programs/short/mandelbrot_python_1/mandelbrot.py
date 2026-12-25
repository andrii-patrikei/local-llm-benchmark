import json
import time
import os
import numpy as np
from multiprocessing import Pool

W = 2000
H = 2000
MAX_ITER = 1000
BLOCK_ROWS = 25


def grid_coords(nrows, ncols):
    xs = -2.0 + 2.5 * np.arange(ncols, dtype=np.float64) / (ncols - 1)
    ys = 1.25 - 2.5 * np.arange(nrows, dtype=np.float64) / (nrows - 1)
    return xs, ys


def simple_counts(nrows, ncols, max_iter=1000):
    """Plain loops, double precision (Python float / complex)."""
    out = np.zeros((nrows, ncols), dtype=np.uint16)
    for i in range(nrows):
        y = 1.25 - 2.5 * i / (nrows - 1)
        for j in range(ncols):
            x = -2.0 + 2.5 * j / (ncols - 1)
            c = complex(x, y)
            z = 0j
            cnt = 0
            for n in range(1, max_iter + 1):
                z = z * z + c
                if abs(z) > 2.0:
                    cnt = n
                    break
            out[i, j] = cnt
    return out


def _compute_block_inner(cr, ci, max_iter=1000):
    shape = cr.shape
    zr = np.zeros(shape, dtype=np.float64)
    zi = np.zeros(shape, dtype=np.float64)
    counts = np.zeros(shape, dtype=np.uint16)
    active = np.ones(shape, dtype=bool)

    n = 0
    while n < max_iter:
        n += 1
        zr_new = zr * zr - zi * zi + cr
        zi_new = 2.0 * (zr * zi) + ci
        zr, zi = zr_new, zi_new
        esc = active & (zr * zr + zi * zi > 4.0)
        if np.any(esc):
            counts[esc] = n
            active[esc] = False
            zr[esc] = 0.0
            zi[esc] = 0.0
        if not np.any(active):
            return counts
        # Compress once the active set is small enough.
        if n >= 20 and np.count_nonzero(active) < 0.45 * cr.size:
            idx = np.flatnonzero(active.ravel())
            zr = zr.ravel()[idx]
            zi = zi.ravel()[idx]
            cr = cr.ravel()[idx]
            ci = ci.ravel()[idx]
            # counts for active points are all zero so far; track them
            # separately from now on.
            active_counts = np.zeros(idx.shape[0], dtype=np.uint16)
            break
    else:
        return counts

    # Phase 2: 1-D active-only arrays.
    alive = np.ones(idx.shape[0], dtype=bool)
    while n < max_iter:
        n += 1
        zr_new = zr * zr - zi * zi + cr
        zi_new = 2.0 * (zr * zi) + ci
        zr, zi = zr_new, zi_new
        esc = alive & (zr * zr + zi * zi > 4.0)
        if np.any(esc):
            active_counts[esc] = n
            alive[esc] = False
            zr[esc] = 0.0
            zi[esc] = 0.0
        if not np.any(alive):
            break
        # Periodically drop escaped points to keep arrays small.
        if n % 50 == 0 and np.count_nonzero(alive) < alive.shape[0]:
            keep = np.flatnonzero(alive)
            if keep.shape[0] < alive.shape[0]:
                dropped = np.flatnonzero(~alive)
                counts.ravel()[idx[dropped]] = active_counts[dropped]
                zr, zi, cr, ci = zr[keep], zi[keep], cr[keep], ci[keep]
                active_counts = active_counts[keep]
                idx = idx[keep]
                alive = np.ones(keep.shape[0], dtype=bool)
    counts.ravel()[idx] = active_counts
    return counts


def compute_block(cr, ci, max_iter=1000):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return _compute_block_inner(cr, ci, max_iter)


def fast_counts_rows(start_row, nrows, ncols=2000, max_iter=1000,
                     block_rows=BLOCK_ROWS):
    """Compute counts for rows [start_row, start_row+nrows)."""
    xs = -2.0 + 2.5 * np.arange(ncols, dtype=np.float64) / (ncols - 1)
    out = np.zeros((nrows, ncols), dtype=np.uint16)
    for b in range(0, nrows, block_rows):
        rows = min(block_rows, nrows - b)
        ys = 1.25 - 2.5 * np.arange(start_row + b, start_row + b + rows,
                                     dtype=np.float64) / (H - 1)
        cr = np.tile(xs, (rows, 1))
        ci = np.tile(ys[:, None], (1, ncols))
        out[b:b + rows] = compute_block(cr, ci, max_iter)
    return out


def fast_counts(nrows, ncols, max_iter=1000):
    """Fast version for a general grid (used for the 60x60 test)."""
    xs, ys = grid_coords(nrows, ncols)
    out = np.zeros((nrows, ncols), dtype=np.uint16)
    for b in range(0, nrows, BLOCK_ROWS):
        rows = min(BLOCK_ROWS, nrows - b)
        cr = np.tile(xs, (rows, 1))
        ci = np.tile(ys[b:b + rows, None], (1, ncols))
        out[b:b + rows] = compute_block(cr, ci, max_iter)
    return out


def _worker(args):
    start_row, nrows = args
    return fast_counts_rows(start_row, nrows)


def compute_full_fast():
    chunk_rows = 125
    tasks = [(s, chunk_rows) for s in range(0, H, chunk_rows)]
    nworkers = min(4, os.cpu_count() or 1)
    t0 = time.perf_counter()
    if nworkers > 1:
        with Pool(nworkers) as pool:
            chunks = pool.map(_worker, tasks)
    else:
        chunks = [_worker(t) for t in tasks]
    seconds = time.perf_counter() - t0
    return chunks, seconds


def main():
    # 1) Test simple vs fast on a small 60x60 grid.
    simple = simple_counts(60, 60)
    fast = fast_counts(60, 60)
    if not np.array_equal(simple, fast):
        bad = np.argwhere(simple != fast)
        raise SystemExit(f"MISMATCH on 60x60 at {bad[:10]}")
    print("60x60 simple == fast")

    # 2) Full grid with the fast version, in row blocks.
    chunks, seconds = compute_full_fast()
    with open("counts.bin", "wb") as f:
        for chunk in chunks:
            chunk.astype("<u2").tofile(f)
    total = H * W
    zeros = sum(int(np.count_nonzero(chunk == 0)) for chunk in chunks)
    area = (zeros / total) * 6.25
    with open("results.json", "w") as f:
        json.dump({"area": area, "seconds": seconds}, f)
    print(f"area={area} seconds={seconds:.2f} bytes={total*2}")


if __name__ == "__main__":
    main()
