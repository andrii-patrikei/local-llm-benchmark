import json
import multiprocessing
import time

import numpy as np

N, STEPS = 2000, 1000


def simple(x, y):
    a = b = 0.0
    for n in range(1, STEPS + 1):
        a, b = a * a - b * b + x, 2 * a * b + y
        if a * a + b * b > 4:
            return n
    return 0


def block(job):
    """The counts of the rows from first to last - 1 of a grid with n x n points."""
    first, last, n = job
    x, y = np.meshgrid(-2 + 2.5 * np.arange(n) / (n - 1), 1.25 - 2.5 * np.arange(first, last) / (n - 1))
    x, y, out = x.ravel(), y.ravel(), np.zeros(x.size, np.uint16)
    q = (x - 0.25) ** 2 + y * y                             # the two largest parts of the set need no steps
    left = np.flatnonzero(~((q * (q + x - 0.25) <= 0.25 * y * y) | ((x + 1) ** 2 + y * y <= 0.0625)))
    x, y = x[left], y[left]
    a, b = np.zeros_like(x), np.zeros_like(x)
    for step in range(1, STEPS + 1):
        a, b = a * a - b * b + x, 2 * a * b + y
        gone = a * a + b * b > 4
        if gone.any():
            out[left[gone]] = step
            stay = ~gone
            left, x, y, a, b = left[stay], x[stay], y[stay], a[stay], b[stay]
    return out.reshape(last - first, n)


if __name__ == "__main__":
    small = [[simple(-2 + 2.5 * j / 59, 1.25 - 2.5 * i / 59) for j in range(60)] for i in range(60)]
    assert np.array_equal(block((0, 60, 60)), small)
    start, inside = time.time(), 0
    with multiprocessing.Pool(4) as pool, open("counts.bin", "wb") as f:
        for part in pool.imap(block, [(r, min(r + 40, N), N) for r in range(0, N, 40)]):
            f.write(part.astype("<u2").tobytes())
            inside += int((part == 0).sum())
    with open("results.json", "w") as f:
        json.dump({"area": inside / N**2 * 6.25, "seconds": time.time() - start}, f)
