import numpy as np
import movement_lab as ml
import som_core


def _norm_rows(A):
    A = A - A.mean(1, keepdims=True)
    return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)


def _train_map_euc(Z, seed, size, passes, alpha=(0.05, 0.01)):
    G, r = ml.lattice(size), ml.RRandom(seed)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    lib = som_core.lib()
    if lib is not None:
        return som_core.robust(W, np.ascontiguousarray(Z), G, pick, alpha,
                               float(np.quantile(G, 2 / 3)), 0, clip)
    r0, S = float(np.quantile(G, 2 / 3)), len(pick)
    for s, i in enumerate(pick):
        f = s / S
        rad, a, e = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f, Z[i] - W
        b = (e * e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * np.clip(e[near], -clip, clip)
    return W


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _norm_rows(np.clip(Ztr, -3, 3)), _norm_rows(np.clip(Zte, -3, 3))
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = _train_map_euc(Ztr, 1000 * seed + i, size, passes)
        a = ((Ztr[:, None, :] - W) ** 2).sum(2).argmin(1)
        b = ((Zte[:, None, :] - W) ** 2).sum(2).argmin(1)
        C = ml.links(Ztr, W, False) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = ml.top_vectors(S, ml.GROUPS)
    lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)