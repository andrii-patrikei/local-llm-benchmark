import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def whiten(A, B, eps_frac=0.01):
    C = np.cov(A.T)
    w, V = np.linalg.eigh(C)
    eps = eps_frac * w.max()
    M = V @ np.diag(1.0 / np.sqrt(w + eps)) @ V.T
    return A @ M, B @ M


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Ztr, Zte = whiten(Ztr, Zte)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(20):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        L = links(Ztr, W)
        selfc = np.bincount(a, minlength=len(W))
        L = L / np.sqrt(selfc[:, None] + 1) / np.sqrt(selfc[None, :] + 1)
        C = L + 0.5 * np.eye(len(W))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 20
        T += Q[np.ix_(b, a)] / 20
    w, U, d = top_vectors(S, GROUPS)
    Uu = unit_rows(U)

    # hierarchical cut: coarse 6-means, split the densest coarse group with 2-means
    lab6, _ = kmeans(Uu, 6, seed)
    dens = [S[np.ix_(lab6 == g, lab6 == g)].sum() for g in range(6)]
    dg = int(np.argmax(dens))
    m = lab6 == dg
    if m.sum() >= 4:
        sl, _ = kmeans(Uu[m], 2, seed + 1)
        lab = np.zeros(len(Uu), int)
        idx = 0
        for g in range(6):
            if g == dg:
                continue
            lab[lab6 == g] = idx
            idx += 1
        lab[m] = 5 + sl
    else:
        lab = lab6

    n = int(lab.max()) + 1
    centres = np.stack([Uu[lab == j].mean(0) if (lab == j).any() else np.zeros(U.shape[1])
                        for j in range(n)])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)