import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, GROUPS


def _cap_kmeans(U, k, seed, double_idx, starts=20):
    n = len(U)
    caps = np.full(k, int(np.ceil(n / k)), dtype=int)
    caps[double_idx] = int(np.ceil(2 * n / k))
    best = (np.inf, None, None)
    for s in range(starts):
        rng = np.random.default_rng(seed * 10000 + double_idx * 100 + s)
        C = U[[rng.integers(n)]]
        while len(C) < k:
            d2 = ((U[:, None] - C[None]) ** 2).sum(2).min(1)
            tot = d2.sum()
            C = np.vstack([C, U[rng.choice(n, p=d2 / tot) if tot > 0 else rng.integers(n)]])
        lab = None
        for _ in range(30):
            d = np.sqrt(((U[:, None] - C[None]) ** 2).sum(2))
            order = np.argsort(d, axis=1)
            margin = d[np.arange(n), order[:, 1]] - d[np.arange(n), order[:, 0]]
            rem = caps.copy()
            new = np.empty(n, dtype=int)
            for i in np.argsort(-margin, kind="stable"):
                for j in order[i]:
                    if rem[j] > 0:
                        new[i] = j
                        rem[j] -= 1
                        break
                else:
                    new[i] = order[i, 0]
            if lab is not None and np.array_equal(new, lab):
                lab = new
                break
            lab = new
            C = np.stack([U[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        cost = ((U - C[lab]) ** 2).sum()
        if cost < best[0]:
            best = (cost, lab, C)
    return best[1], best[2]


def _vote_links_cap(Ztr, Zte, seed, maps=20, size=7, passes=200):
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
    Uu = unit_rows(U)
    best = None
    for dbl in range(GROUPS):
        lab, centres = _cap_kmeans(Uu, GROUPS, seed, dbl, starts=20)
        cost = ((Uu - centres[lab]) ** 2).sum()
        if best is None or cost < best[0]:
            best = (cost, lab, centres)
    _, lab, centres = best
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return _vote_links_cap(Ztr, Zte, seed, maps=20, size=7, passes=200)
