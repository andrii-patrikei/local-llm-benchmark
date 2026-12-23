import numpy as np
from movement_lab import lattice, dist, links, top_vectors, kmeans, unit_rows, RRandom


def train_map_avg(Z, seed, size=5, passes=200, alpha=(0.05, 0.01), frac=0.3):
    """Same schedule, Manhattan winner and clipped pull as train_map (robust=True).
    The returned prototypes are the mean of the copies taken at the end of the last
    frac of the passes."""
    G, r = lattice(size), RRandom(seed)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    r0, S = float(np.quantile(G, 2 / 3)), len(pick)
    per = len(Z)
    keep_from = int(np.ceil(passes * (1 - frac)))
    import ctypes
    f8, i4 = np.ctypeslib.ndpointer(np.float64, flags="C"), np.ctypeslib.ndpointer(np.int32, flags="C")
    lib = ctypes.CDLL("/home/claude/race/engine/fast/avg.so")
    lib.run_avg.argtypes = [f8, f8, ctypes.c_int64, ctypes.c_int64, f8, i4, ctypes.c_int64, *[ctypes.c_double] * 4, ctypes.c_int64, ctypes.c_int64, f8]
    acc, cnt = np.zeros_like(W), passes - keep_from
    assert lib.run_avg(np.ascontiguousarray(Z), np.ascontiguousarray(W), len(W), W.shape[1], np.ascontiguousarray(G, dtype=float), pick, S, alpha[0], alpha[1], r0, clip, per, keep_from, acc) == 0
    return acc / cnt


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map_avg(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
