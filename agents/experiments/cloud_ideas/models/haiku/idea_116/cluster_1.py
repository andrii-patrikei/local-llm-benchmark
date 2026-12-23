import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows


def average_linkage(X, k):
    """Bottom-up average linkage: merge the two closest groups until k remain.
    Returns (label of each row, centres)."""
    n = len(X)
    D = np.sqrt(np.maximum(((X[:, None] - X[None]) ** 2).sum(2), 0))
    np.fill_diagonal(D, np.inf)
    size = np.ones(n)
    members = {i: [i] for i in range(n)}
    active = list(range(n))
    while len(active) > k:
        sub = D[np.ix_(active, active)]
        p = np.argmin(sub)
        a, b = active[p // len(active)], active[p % len(active)]
        if a > b:
            a, b = b, a
        # Lance-Williams update for average linkage: new cluster kept at index a
        new = (size[a] * D[a] + size[b] * D[b]) / (size[a] + size[b])
        D[a] = new
        D[:, a] = new
        D[a, a] = np.inf
        D[b] = np.inf
        D[:, b] = np.inf
        size[a] += size[b]
        members[a] += members.pop(b)
        active.remove(b)
    lab = np.zeros(n, dtype=int)
    centres = np.zeros((k, X.shape[1]))
    for g, key in enumerate(active):
        idx = members[key]
        lab[idx] = g
        centres[g] = X[idx].mean(0)
    return lab, centres


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    GROUPS = 7
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    X = unit_rows(U)
    lab, centres = average_linkage(X, GROUPS)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
