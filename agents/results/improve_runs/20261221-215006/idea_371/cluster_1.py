import numpy as np
from movement_lab import lattice, RRandom, top_vectors, kmeans, unit_rows, GROUPS

MAPS, SIZE, PASSES = 16, 8, 100


def _train(Z, G, seed_i, passes, M, rad0, clip, nbr, nbd):
    """Robust online SOM; the winner is the node with the smallest median Manhattan
    distance over three random 20-feature subsets, the pull is clipped as usual."""
    r = RRandom(seed_i)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    n, m = len(pick), len(W)
    ee = np.empty((m, Z.shape[1]))
    ae = np.empty((m, Z.shape[1]))
    d = np.empty((m, 3))
    a0, a1 = 0.05, 0.01
    for s in range(n):
        i = pick[s]
        np.subtract(Z[i], W, out=ee)
        np.abs(ee, out=ae)
        np.matmul(ae, M, out=d)          # three subset sums in one matmul
        np.sort(d, axis=1)
        b = int(np.argmin(d[:, 1]))      # median of the three
        f = s / n
        rad = rad0 * (1 - f)
        if rad < 1.0:
            rad = 0.5
        a = a0 - (a0 - a1) * f
        k = int(np.searchsorted(nbd[b], rad, side="right"))
        idx = nbr[b][:k]
        W[idx] += a * np.clip(ee[idx], -clip, clip)
    return W


def _dist(A, B, subs):
    """Median over the three random feature subsets of the Manhattan distance."""
    out = None
    for s in subs:
        d = np.abs(A[:, None, s] - B[None, :, s]).sum(2)
        out = d if out is None else np.dstack([out, d])
    return np.median(out, axis=2)


def _top2(D):
    part = np.argpartition(D, 1, axis=1)[:, :2]
    rows = np.arange(D.shape[0])[:, None]
    return part[rows, D[rows, part].argsort(1)]


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    Ztr, Zte = np.ascontiguousarray(Ztr), np.ascontiguousarray(Zte)
    rng = np.random.default_rng(1000 + seed)
    subs = [rng.choice(27, 20, replace=False) for _ in range(3)]
    M = np.zeros((27, 3))
    for j, s in enumerate(subs):
        M[s, j] = 1.0
    G = lattice(SIZE)
    rad0 = float(np.quantile(G, 2 / 3))
    clip = float(np.sqrt(Ztr.var(0, ddof=1).mean()))
    nbr, nbd = [], []
    for b in range(len(G)):
        o = np.argsort(G[b])
        nbr.append(o)
        nbd.append(G[b][o])
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(MAPS):
        W = _train(Ztr, G, 1000 * seed + i, PASSES, M, rad0, clip, nbr, nbd)
        two = _top2(_dist(Ztr, W, subs))
        a = two[:, 0]
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (two[:, 0], two[:, 1]), 1)
        C += C.T
        C += np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / MAPS
        b = _top2(_dist(Zte, W, subs))[:, 0]
        T += Q[np.ix_(b, a)] / MAPS
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
