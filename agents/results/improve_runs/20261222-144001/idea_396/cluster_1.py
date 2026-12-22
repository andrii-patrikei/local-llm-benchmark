import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def whiten(A, B, eps_frac=0.01):
    C = np.cov(A.T)
    w, V = np.linalg.eigh(C)
    eps = eps_frac * w.max()
    M = V @ np.diag(1.0 / np.sqrt(w + eps)) @ V.T
    return A @ M, B @ M


def _run(Ztr, Zte, seed, weights=None, nmaps=20, size=7, passes=200):
    """The vote pipeline; with weights, each map is trained on a resampled balanced set."""
    n = len(Ztr)
    S = np.zeros((n, n))
    T = np.zeros((len(Zte), n))
    for i in range(nmaps):
        ms = 1000 * seed + i
        if weights is None:
            Zb = Ztr
        else:
            rng = np.random.default_rng(ms + 7)
            idx = rng.choice(n, size=n, replace=True, p=weights / weights.sum())
            Zb = Ztr[idx]
        W = train_map(Zb, ms, size, passes=passes)
        L = links(Zb, W)
        selfc = np.bincount(dist(Zb, W).argmin(1), minlength=len(W))
        L = L / np.sqrt(selfc[:, None] + 1) / np.sqrt(selfc[None, :] + 1)
        C = L + 0.5 * np.eye(len(W))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        S += Q[np.ix_(a, a)] / nmaps
        T += Q[np.ix_(b, a)] / nmaps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Ztr, Zte = whiten(Ztr, Zte)
    lab0, _ = _run(Ztr, Zte, seed)
    cnt = np.bincount(lab0, minlength=GROUPS).astype(float)
    weights = 1.0 / np.maximum(cnt[lab0], 1.0)
    return _run(Ztr, Zte, seed, weights=weights)