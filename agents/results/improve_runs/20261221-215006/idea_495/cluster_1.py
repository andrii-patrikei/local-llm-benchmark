import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


def ensemble(Ztr, Zte, seed, maps=30, size=8, passes=100):
    """The 30-map vote of best.py, written out so the two passes can share it."""
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def group_clip(Z, g, k=3.0):
    """Clip every row to its own group's median +/- k*MAD, column by column."""
    Zc = Z.copy()
    for lab in range(GROUPS):
        m = (g == lab)
        rows = Z[m]
        if len(rows) < 3:
            continue
        med = np.median(rows, 0)
        mad = np.median(np.abs(rows - med), 0)
        ok = mad > 1e-6
        sub = rows.copy()
        sub[:, ok] = np.clip(rows[:, ok], (med - k * mad)[ok], (med + k * mad)[ok])
        Zc[m] = sub
    return Zc


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = ensemble(Ztr, Zte, seed)          # pass 1: global +/-3 clip, as in best.py
    Z2, T2 = group_clip(Ztr, gtr), group_clip(Zte, gte)
    return ensemble(Z2, T2, seed)                # pass 2: per-group median/MAD clip
