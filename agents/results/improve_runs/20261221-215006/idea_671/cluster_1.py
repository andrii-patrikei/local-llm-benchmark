import math
import numpy as np
from movement_lab import train_map, dist, top_vectors, unit_rows, pam, links


def _quantile_table(N):
    tab = np.empty(N)
    s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p:
                lo = mid
            else:
                hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab


def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float)
    Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)


def _coassociation(Ztr, Zte, seed, maps=30, size=8, passes=100):
    """Averaged co-association of training rows (S) and of test rows with training
    rows (T), built from short robust maps as in vote_links."""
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
    return S, T


def _align(lab, ref):
    """Relabel the groups of `lab` so they match the groups of `ref` as well as
    possible (greedy matching by overlap on the rows)."""
    O = np.zeros((7, 7), int)
    for a in range(7):
        for b in range(7):
            O[a, b] = int(np.count_nonzero((ref == a) & (lab == b)))
    out = np.arange(7)
    used = set()
    while True:
        O2 = O.copy()
        for b in used:
            O2[:, b] = -1
        a, b = np.unravel_index(int(np.argmax(O2)), O2.shape)
        if O2[a, b] <= 0:
            break
        out[b] = a
        used.add(b)
    return out[lab]


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S, T = _coassociation(Ztr, Zte, seed)
    rsT = np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None]
    readings = []
    for k in (5, 6, 7, 8, 9):
        w, Vv, d = top_vectors(S, k + 1)
        U = unit_rows(Vv[:, 1:])          # leading (degree) vector excluded
        lab = pam(dist(U, U, manhattan=False), 7)
        C = np.stack([U[lab == j].mean(0) if (lab == j).any() else U[j] for j in range(7)])
        P = unit_rows(T / rsT / d @ U / np.maximum(w[1:], 1e-9))   # test rows, same space
        gl = ((P[:, None] - C[None]) ** 2).sum(2).argmin(1)
        readings.append((lab, gl))
    ref_lab = readings[2][0]
    vt, ve = [], []
    for i, (lab, gl) in enumerate(readings):
        if i != 2:
            out = _align(lab, ref_lab)
            lab, gl = out[lab], out[gl]
        vt.append(lab)
        ve.append(gl)
    vt = np.array(vt)
    ve = np.array(ve)
    gtr = np.array([np.bincount(vt[:, r], minlength=7).argmax() for r in range(len(Ztr))])
    gte = np.array([np.bincount(ve[:, r], minlength=7).argmax() for r in range(len(Zte))])
    return gtr, gte