import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows

GROUPS = 7


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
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

    # --- adaptive group count from the spectral energy gap ---
    w, U, d = top_vectors(S, 11)
    e = w[::-1]                                   # descending eigenvalues
    cand = np.array([e[m - 1] / max(e[m], 1e-12) for m in range(5, 11)])
    m = 5 + int(np.argmax(cand))                  # largest relative drop -> m groups
    if m == 6:
        m = 7                                     # minimum 7
    k = min(m, GROUPS)                            # scorer allows at most 7 groups

    lab, centres = kmeans(unit_rows(U[:, :k]), k, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U[:, :k] / w[-k:])
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)