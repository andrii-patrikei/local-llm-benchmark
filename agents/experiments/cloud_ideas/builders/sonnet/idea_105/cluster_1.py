import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans

SMALL, FINAL, STEADY = 14, 7, 50.0


def merge_small(X, small, k):
    """Merge the small groups of the rows X until FINAL are left. Returns the final number
    of each of the k small groups (-1 for a small group without rows)."""
    group = small.copy()
    owner = np.arange(k)
    owner[np.bincount(small, minlength=k) == 0] = -1
    while len(np.unique(group)) > FINAL:
        ids = np.unique(group)
        n = {g: (group == g).sum() for g in ids}
        m = {g: X[group == g].mean(0) for g in ids}
        S = {g: (X[group == g] - m[g]).T @ (X[group == g] - m[g]) for g in ids}
        P = sum(S.values()) / (len(X) - len(ids))
        P = P + 0.1 * np.mean(np.diag(P)) * np.eye(X.shape[1])
        best = None
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                C = (S[a] + S[b] + STEADY * P) / (n[a] + n[b] + STEADY)
                d = m[a] - m[b]
                cost = n[a] * n[b] / (n[a] + n[b]) * (d @ np.linalg.solve(C, d))
                if best is None or cost < best[0]:
                    best = (cost, a, b)
        _, a, b = best
        group[group == b] = a
        owner[owner == b] = a
    ids = np.unique(group)
    return np.where(owner >= 0, np.searchsorted(ids, owner), -1)


def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, SMALL)
    lab, centres = kmeans(unit_rows(U), SMALL, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    final = merge_small(Ztr, lab, SMALL)
    empty = np.where(final < 0)[0]
    if len(empty):
        full = np.where(final >= 0)[0]
        final[empty] = final[full[dist(centres[empty], centres[full], False).argmin(1)]]
    return final[lab], final[((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)]
