import numpy as np
from itertools import permutations
from movement_lab import (train_map, links, dist, top_vectors, unit_rows,
                          kmeans, read_links, GROUPS)

_PERMS = np.array(list(permutations(range(GROUPS))))
_COLS = np.arange(GROUPS)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    ntr, nte = len(Ztr), len(Zte)
    S = np.zeros((ntr, ntr))
    Tsum = np.zeros((nte, ntr))
    As, Bs, Ls = [], [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        Tsum += Q[np.ix_(b, a)] / maps
        As.append(a); Bs.append(b); Ls.append(read_links(Ztr, W, 1000 * seed + i))
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(Tsum / np.sqrt(np.maximum(Tsum.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    A = np.zeros((maps, nte), int)
    for i in range(maps):
        cont = np.bincount(Ls[i][As[i]] * GROUPS + lab,
                           minlength=GROUPS * GROUPS).reshape(GROUPS, GROUPS)
        p = _PERMS[(cont[_PERMS, _COLS]).sum(1).argmax()]
        A[i] = p[Ls[i][Bs[i]]]
    H = np.zeros(nte)
    for j in range(nte):
        cnt = np.bincount(A[:, j], minlength=GROUPS) / maps
        nz = cnt[cnt > 0]
        H[j] = -(nz * np.log(nz)).sum()
    hi = np.where(H > 1.5)[0]
    if len(hi):
        nn = dist(Zte[hi], Ztr).argmin(1)
        gte[hi] = lab[nn]
    return lab, gte