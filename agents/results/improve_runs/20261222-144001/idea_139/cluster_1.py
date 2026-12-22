import numpy as np
from movement_lab import train_map, links, dist


def _components(A):
    n = len(A)
    lab = -np.ones(n, int)
    c = 0
    for i in range(n):
        if lab[i] >= 0:
            continue
        stack = [i]
        lab[i] = c
        while stack:
            u = stack.pop()
            for v in np.flatnonzero(A[u]):
                if lab[v] < 0:
                    lab[v] = c
                    stack.append(v)
        c += 1
    return lab, c


def _renumber(lab):
    u = np.unique(lab)
    r = np.zeros(u.max() + 1, int)
    r[u] = np.arange(len(u))
    return r[lab]


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S = np.zeros((len(Ztr), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
    # step 1-3: mutual 7-NN graph on S
    near = np.argsort(-S, 1)[:, :7]
    A = np.zeros_like(S, bool)
    A[np.arange(len(S))[:, None], near] = True
    A &= A.T
    # step 4: connected components, merge smallest by centroid distance until 7
    lab, nc = _components(A)
    while nc > 7:
        sizes = np.bincount(lab, minlength=nc)
        cent = np.stack([Ztr[lab == j].mean(0) for j in range(nc)])
        j = int(np.lexsort((np.arange(nc), sizes))[0])
        d = dist(cent[None], cent)[0]
        d[j] = np.inf
        lab[lab == j] = int(d.argmin())
        nc -= 1
        lab = _renumber(lab)
    # step 5: test rows to the nearest component centroid (feature space)
    g = int(lab.max()) + 1
    cent = np.stack([Ztr[lab == j].mean(0) for j in range(g)])
    gte = dist(Zte, cent, False).argmin(1)
    return lab, gte