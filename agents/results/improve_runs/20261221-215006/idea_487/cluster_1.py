import numpy as np
from movement_lab import vote_links


def _rank_training(Ztr):
    """Per-column average ranks of the training rows, scaled to [-1, 1]."""
    n, p = Ztr.shape
    out = np.empty((n, p), dtype=float)
    for j in range(p):
        order = np.argsort(Ztr[:, j], kind="mergesort")
        vals = Ztr[order, j]
        ranks = np.empty(n, dtype=float)
        i = 0
        while i < n:
            k = i
            while k + 1 < n and vals[k + 1] == vals[i]:
                k += 1
            ranks[order[i:k + 1]] = 0.5 * (i + k)
            i = k + 1
        out[:, j] = ranks * 2.0 / (n - 1) - 1.0
    return out, order, vals


def _place_test(Zte, sorted_vals, n):
    """Same rank scale: each test value gets its mid-position among training values."""
    out = np.empty((Zte.shape[0], Zte.shape[1]), dtype=float)
    for j in range(Zte.shape[1]):
        left = np.searchsorted(sorted_vals[:, j], Zte[:, j], side="left")
        right = np.searchsorted(sorted_vals[:, j], Zte[:, j], side="right")
        pos = 0.5 * (left - 1 + right)
        out[:, j] = np.clip(pos * 2.0 / (n - 1) - 1.0, -1.0, 1.0)
    return out


def cluster(Ztr, Zte, seed):
    Ztr = np.asarray(Ztr, dtype=float)
    Zte = np.asarray(Zte, dtype=float)
    Z, order, vals = _rank_training(Ztr)
    # sorted_vals per column: reorder original matrix by the per-column order
    sorted_vals = np.empty_like(Ztr)
    for j in range(Ztr.shape[1]):
        sorted_vals[:, j] = Ztr[order[:, j], j]
    B = _place_test(Zte, sorted_vals, len(Ztr))
    return vote_links(Z, B, seed, maps=30, size=8, passes=100)