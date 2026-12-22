import numpy as np
from movement_lab import train_map, dist, links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n = len(Ztr)
    maps, size, passes = 30, 8, 100
    S, T = np.zeros((n, n)), np.zeros((len(Zte), n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps

    # recursive spectral bipartition of the ensemble similarity S
    groups = [np.arange(n)]
    while len(groups) < 7:
        gi = max(range(len(groups)), key=lambda g: (len(groups[g]), -g))
        rows = groups[gi]
        m = len(rows)
        if m < 4:
            break
        sub = S[np.ix_(rows, rows)]
        deg = sub.sum(1)
        dinv = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
        L = np.eye(m) - sub * dinv[:, None] * dinv[None, :]
        _, v = np.linalg.eigh(L)
        fiedler = v[:, 1]
        best = None
        for q in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            t = np.quantile(fiedler, q)
            mask = fiedler < t
            if mask.all() or (~mask).all():
                continue
            cut = sub[np.ix_(mask, ~mask)].sum()
            volA, volB = deg[mask].sum(), deg[~mask].sum()
            if volA <= 0 or volB <= 0:
                continue
            ncut = cut / volA + cut / volB
            if best is None or ncut < best[0]:
                best = (ncut, mask)
        if best is None:
            break
        mask = best[1]
        groups[gi] = rows[mask]
        groups.append(rows[~mask])

    lab = np.zeros(n, int)
    for gi, rows in enumerate(groups):
        lab[rows] = gi
    # place each test row by its largest average similarity to a training group
    A = np.zeros((len(Zte), len(groups)))
    for gi, rows in enumerate(groups):
        A[:, gi] = T[:, rows].mean(1)
    return lab, A.argmax(1)