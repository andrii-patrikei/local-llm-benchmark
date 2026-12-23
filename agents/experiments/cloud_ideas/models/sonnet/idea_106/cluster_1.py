import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans

K = 14


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps = 20
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, K)
    lab, centres = kmeans(unit_rows(U), K, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    te = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    groups = [[j] for j in range(K) if (lab == j).any()]
    while len(groups) > 7:
        M = np.stack([np.isin(lab, g).astype(float) for g in groups])
        n = M.sum(1)
        A = M @ S @ M.T / np.outer(n, n)
        R = A / np.sqrt(np.outer(np.diag(A), np.diag(A)))
        np.fill_diagonal(R, -np.inf)
        i, j = sorted(divmod(int(R.argmax()), len(groups)))
        groups[i] += groups.pop(j)
    to = np.zeros(K, int)
    for g, members in enumerate(groups):
        to[members] = g
    return to[lab], to[te]


if __name__ == "__main__":
    from movement_lab import score
    import time
    t = time.time()
    def f(A, B, s):
        a, b = cluster(A, B, s)
        print("sizes", np.bincount(a))
        return a, b
    print(score(f, sets=("rqa",), seeds=(1,)), time.time() - t)
