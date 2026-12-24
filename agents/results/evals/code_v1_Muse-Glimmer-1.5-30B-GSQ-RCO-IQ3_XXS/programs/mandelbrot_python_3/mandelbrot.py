import numpy as np
import json
import time

MAX_ITER = 1000

def simple_count(x, y):
    zr = 0.0
    zi = 0.0
    for n in range(1, MAX_ITER + 1):
        zr, zi = zr * zr - zi * zi + x, 2.0 * zr * zi + y
        if zr * zr + zi * zi > 4.0:
            return n
    return 0

def simple_grid(rows, cols):
    out = np.zeros((rows, cols), dtype=np.uint16)
    for i in range(rows):
        y = 1.25 - 2.5 * i / (rows - 1) if rows > 1 else 1.25
        for j in range(cols):
            x = -2.0 + 2.5 * j / (cols - 1) if cols > 1 else -2.0
            out[i, j] = simple_count(x, y)
    return out

def fast_block_counts(xs, ys):
    """xs, ys are 1-D float64 arrays of the same length (points in a block).
    Returns uint16 counts. Only active points are kept after each step."""
    n = xs.size
    counts = np.zeros(n, dtype='<u2')
    # active arrays
    xa = xs
    ya = ys
    zr = np.zeros(n, dtype=np.float64)
    zi = np.zeros(n, dtype=np.float64)
    idx = np.arange(n)
    for step in range(1, MAX_ITER + 1):
        zr_new = zr * zr - zi * zi + xa
        zi_new = 2.0 * zr * zi + ya
        sq = zr_new * zr_new + zi_new * zi_new
        escaped = sq > 4.0
        if np.any(escaped):
            counts[idx[escaped]] = step
            keep = ~escaped
            if not np.any(keep):
                break
            # compact survivors
            zr = zr_new[keep]
            zi = zi_new[keep]
            xa = xa[keep]
            ya = ya[keep]
            idx = idx[keep]
        else:
            # no escapes: advance all active points
            zr = zr_new
            zi = zi_new
    return counts

def fast_grid(rows, cols, block_rows=100, outfile=None):
    """Compute counts row-block by row-block.
    If outfile is given, write uint16 little-endian blocks directly and
    return None. Otherwise return a (rows, cols) uint16 array."""
    xs = -2.0 + 2.5 * np.arange(cols, dtype=np.float64) / (cols - 1)
    result = None
    if outfile is None:
        result = np.zeros((rows, cols), dtype='<u2')
    f = None
    if outfile is not None:
        f = open(outfile, 'wb')
    try:
        for start in range(0, rows, block_rows):
            end = min(start + block_rows, rows)
            ys = 1.25 - 2.5 * np.arange(start, end, dtype=np.float64) / (rows - 1)
            # build block point arrays: row-major, row 0 first
            # ys repeated per row, xs repeated per column
            ya = np.repeat(ys, cols)
            xa = np.tile(xs, end - start)
            block = fast_block_counts(xa, ya)
            block = block.reshape((end - start, cols))
            if f is not None:
                f.write(block.astype('<u2', copy=False).tobytes())
            else:
                result[start:end, :] = block
    finally:
        if f is not None:
            f.close()
    return result

def main():
    # Small-grid test: simple vs fast must agree exactly.
    small_rows, small_cols = 60, 60
    simple = simple_grid(small_rows, small_cols)
    fast = fast_grid(small_rows, small_cols, block_rows=20)
    if not np.array_equal(simple, fast):
        raise SystemExit("FAIL: simple and fast grids differ on 60x60 test")
    print("60x60 simple vs fast: identical")

    rows, cols = 2000, 2000
    t0 = time.perf_counter()
    fast_grid(rows, cols, block_rows=100, outfile="counts.bin")
    seconds = time.perf_counter() - t0

    # Compute area from counts.bin without loading it all at once:
    # stream in chunks of one row-block worth.
    total = rows * cols
    zeros = 0
    with open("counts.bin", 'rb') as fh:
        while True:
            chunk = np.fromfile(fh, dtype='<u2', count=100 * cols)
            if chunk.size == 0:
                break
            zeros += int(np.count_nonzero(chunk == 0))
    area = (zeros / total) * 6.25
    print(f"area={area:.6f} seconds={seconds:.3f} zeros={zeros}")
    with open("results.json", 'w') as fh:
        json.dump({"area": area, "seconds": seconds}, fh)

if __name__ == "__main__":
    main()
