import numpy as np
from movement_lab import lattice, dist, links, top_vectors, unit_rows, kmeans


def elastic(Z, seed, size=7, rounds=60):
    G = lattice(size)
    E = ((G > 0) & (G < 1.1)).astype(float)
    L = np.diag(E.sum(1)) - E
    rng = np.random.default_rng(seed)
    W = Z[rng.choice(len(Z), len(G), replace=False)].copy()
    for lam in np.geomspace(10, 0.3, rounds):
        a = dist(Z, W).argmin(1)
        n = np.bincount(a, minlength=len(G))
        s = np.zeros_like(W)
        np.add.at(s, a, Z)
        W = np.linalg.solve(np.diag(n.astype(float)) + lam * L, s)
    return W


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps = 20
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = elastic(Ztr, 1000 * seed + i)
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


if __name__ == "__main__":
    from movement_lab import score
    import time
    t = time.time()
    def f(A, B, s):
        a, b = cluster(A, B, s)
        print("sizes", np.bincount(a))
        return a, b
    print(score(f, sets=("rqa",), seeds=(1,)), time.time() - t)
