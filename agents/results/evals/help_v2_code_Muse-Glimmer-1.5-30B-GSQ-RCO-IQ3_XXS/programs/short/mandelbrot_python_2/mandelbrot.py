import time, json, os
import numpy as np
from multiprocessing import Pool

MAXITER = 1000
NROWS = 2000
NCOLS = 2000

def simple_count(x, y):
    zr = 0.0; zi = 0.0
    for n in range(1, MAXITER + 1):
        zr, zi = zr*zr - zi*zi + x, 2.0*zr*zi + y  # careful: use old zr in second? Python evaluates RHS first, so ok
        # Actually above line uses new zr? No RHS evaluated before assignment, so both use old.
        if zr*zr + zi*zi > 4.0:
            return n
    return 0

def simple_grid(nrows, ncols):
    out = np.zeros((nrows, ncols), dtype=np.uint16)
    for i in range(nrows):
        y = 1.25 - 2.5 * i / (nrows - 1) if nrows > 1 else 1.25
        for j in range(ncols):
            x = -2.0 + 2.5 * j / (ncols - 1) if ncols > 1 else -2.0
            out[i, j] = simple_count(x, y)
    return out

def fast_block(i0, i1, ncols=NCOLS):
    """Vectorised computation for rows [i0, i1). Returns uint16 array."""
    nrows = i1 - i0
    out = np.zeros((nrows, ncols), dtype=np.uint16)
    # Coordinates of all points in block
    js = np.arange(ncols, dtype=np.float64)
    xs = -2.0 + 2.5 * js / (ncols - 1)
    # active arrays
    xr = np.tile(xs, nrows)  # row-major: row0 all cols, etc.
    is_ = np.arange(i0, i1, dtype=np.float64)
    ys = 1.25 - 2.5 * is_ / (NROWS - 1)  # note: use full 2000 denominator for full grid
    # For small-grid testing, denominator should be nrows-1; handle via global? We use a parameter below.
    # This function is used for full grid only when called via worker with ncols=2000.
    # For small test we use fast_grid_small which sets ys appropriately.
    yr = np.repeat(ys, ncols)
    zr = np.zeros_like(xr)
    zi = np.zeros_like(xr)
    ri = np.repeat(np.arange(i0, i1), ncols)
    ci = np.tile(np.arange(ncols), nrows)
    for n in range(1, MAXITER + 1):
        zr2 = zr * zr
        zi2 = zi * zi
        zr_new = zr2 - zi2 + xr
        zi_new = 2.0 * zr * zi + yr
        zr, zi = zr_new, zi_new
        esc = (zr*zr + zi*zi) > 4.0
        if np.any(esc):
            out[ri[esc] - i0, ci[esc]] = n
            keep = ~esc
            if not np.all(keep):
                xr = xr[keep]; yr = yr[keep]
                zr = zr[keep]; zi = zi[keep]
                ri = ri[keep]; ci = ci[keep]
                if xr.size == 0:
                    break
    return out

def fast_grid_general(nrows, ncols):
    """Fast version for arbitrary grid size, using same region formula."""
    block_rows = 20 if nrows > 20 else nrows
    out = np.zeros((nrows, ncols), dtype=np.uint16)
    for i0 in range(0, nrows, block_rows):
        i1 = min(i0 + block_rows, nrows)
        # Compute block with correct y denominator (nrows-1)
        rows = i1 - i0
        js = np.arange(ncols, dtype=np.float64)
        xs = -2.0 + 2.5 * js / (ncols - 1) if ncols > 1 else np.array([-2.0])
        xr = np.tile(xs, rows)
        ys = 1.25 - 2.5 * np.arange(i0, i1, dtype=np.float64) / (nrows - 1) if nrows > 1 else np.array([1.25])
        yr = np.repeat(ys, ncols)
        zr = np.zeros_like(xr); zi = np.zeros_like(xr)
        ri = np.repeat(np.arange(i0, i1), ncols)
        ci = np.tile(np.arange(ncols), rows)
        for n in range(1, MAXITER + 1):
            zr_new = zr*zr - zi*zi + xr
            zi_new = 2.0 * zr * zi + yr
            zr, zi = zr_new, zi_new
            esc = (zr*zr + zi*zi) > 4.0
            if np.any(esc):
                out[ri[esc], ci[esc]] = n
                keep = ~esc
                if not np.all(keep):
                    xr = xr[keep]; yr = yr[keep]; zr = zr[keep]; zi = zi[keep]
                    ri = ri[keep]; ci = ci[keep]
                    if xr.size == 0:
                        break
    return out

def _worker(args):
    i0, i1 = args
    return (i0, fast_block(i0, i1))

def main():
    # Test simple vs fast on 60x60
    print("Testing 60x60...", flush=True)
    s = simple_grid(60, 60)
    f = fast_grid_general(60, 60)
    assert np.array_equal(s, f), "Mismatch on 60x60"
    print("60x60 OK", flush=True)

    # Full grid with 4 processes, blocks of rows
    block = 64
    ranges = [(i, min(i + block, NROWS)) for i in range(0, NROWS, block)]
    start = time.perf_counter()
    total_zero = 0
    # Use imap to preserve order and stream to file
    with open("counts.bin", "wb") as fh:
        with Pool(4) as pool:
            for i0, arr in pool.imap(_worker, ranges):
                fh.write(arr.tobytes())
                total_zero += int(np.sum(arr == 0))
    seconds = time.perf_counter() - start
    area = (total_zero / (NROWS * NCOLS)) * 6.25
    print(f"area={area} seconds={seconds} zero={total_zero}", flush=True)
    with open("results.json", "w") as fh:
        json.dump({"area": area, "seconds": seconds}, fh)

if __name__ == "__main__":
    main()
