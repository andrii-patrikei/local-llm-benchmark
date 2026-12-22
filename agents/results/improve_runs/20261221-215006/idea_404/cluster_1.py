import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS

SIZE, PASSES, PER = 8, 100, 10
ALPHAS = ((0.02, 0.01), (0.05, 0.01), (0.10, 0.02))


def cluster(Ztr, Zte, seed):
    """30 robust maps in three families of ten, one learning-rate pair each.
    Each family's link matrix is normalised once, the three are averaged equally,
    then spectral reading and nearest-centre test placement as in vote_links."""
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m, k = len(Ztr), len(Zte), GROUPS
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for fam, alpha in enumerate(ALPHAS):
        A = np.empty((PER, n), int)
        B = np.empty((PER, m), int)
        C = np.zeros((SIZE * SIZE, SIZE * SIZE))
        for i in range(PER):
            W = train_map(Ztr, 1000 * seed + 37 * fam + i, SIZE, passes=PASSES, alpha=alpha)
            A[i] = dist(Ztr, W).argmin(1)
            B[i] = dist(Zte, W).argmin(1)
            C += links(Ztr, W) + np.diag(2.0 * np.bincount(A[i], minlength=SIZE * SIZE))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        Sf = np.zeros((n, n))
        Tf = np.zeros((m, n))
        for i in range(PER):
            Sf += Q[np.ix_(A[i], A[i])]
            Tf += Q[np.ix_(B[i], A[i])]
        S += Sf / PER
        T += Tf / PER
    S /= len(ALPHAS)
    T /= len(ALPHAS)
    w, U, dd = top_vectors(S, k)
    lab, centres = kmeans(unit_rows(U), k, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
