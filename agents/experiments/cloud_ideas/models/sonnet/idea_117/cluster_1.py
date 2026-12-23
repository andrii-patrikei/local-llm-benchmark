import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, lattice, score

def settle(Z, W):
    G, c = lattice(7), float(np.sqrt(Z.var(0, ddof=1).mean()))
    for _ in range(20):
        a = dist(Z, W).argmin(1)
        M = (G[a] <= 0.5).T                       # node x row
        new = W.copy()
        for j in range(len(W)):
            if M[j].any():
                new[j] = W[j] + 0.5 * np.clip(Z[M[j]] - W[j], -c, c).mean(0)
        W = new
    return W

def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = settle(Ztr, train_map(Ztr, 1000 * seed + i, size, passes=passes))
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
    import time
    t = time.time()
    print(score(cluster, sets=("rqa",), seeds=(1,)), time.time() - t)
