"""Jitter points inside grid cells without hiding any of them."""
import numpy as np


def jitter_in_cells(cells, rng, half_width=0.38, min_dist=0.12, tries=200):
    """Spread points that share a grid cell.

    cells: array (n, 2) of integer (x, y) cell centres, e.g. (col, row).
    rng:   numpy Generator (numpy.random.default_rng(seed)).
    Returns float array (n, 2): each point stays inside its cell
    (|offset| <= half_width) and, where possible, at least min_dist
    away from other points in the same cell.
    """
    cells = np.asarray(cells, dtype=float)
    out = cells.copy()
    placed = {}
    for i, c in enumerate(map(tuple, cells)):
        others = placed.setdefault(c, [])
        best, best_d = None, -1.0
        for _ in range(tries):
            p = np.array(c) + rng.uniform(-half_width, half_width, 2)
            d = min((np.hypot(*(p - q)) for q in others), default=np.inf)
            if d >= min_dist:
                best = p
                break
            if d > best_d:
                best, best_d = p, d
        out[i] = best
        others.append(best)
    return out
