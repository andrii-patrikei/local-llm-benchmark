import numpy as np
from movement_lab import train_map, dist, links, vote_links


def _coassoc(Z, seed, maps, size=8, passes=100):
    """Co-association matrix of an ensemble of short robust maps, built as vote_links does."""
    S = np.zeros((len(Z), len(Z)))
    for i in range(maps):
        W = train_map(Z, 1000 * seed + i, size, passes=passes)
        a = dist(Z, W).argmin(1)
        C = links(Z, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
    return S


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = _coassoc(Ztr, seed, 30)
    agree = np.empty(Ztr.shape[1])
    for j in range(Ztr.shape[1]):
        Zj = Ztr.copy()
        Zj[:, j] = 0.0
        Sj = _coassoc(Zj, seed, 8)
        agree[j] = (Sj * S).sum() / (S * S).sum()
    w = agree / agree.mean()
    return vote_links(Ztr * w, Zte * w, seed, maps=30, size=8, passes=100)