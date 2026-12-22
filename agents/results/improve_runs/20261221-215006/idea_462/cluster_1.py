import numpy as np
from movement_lab import train_map, dist, vote_links


def _ari(a, b):
    la, lb = np.unique(a, return_inverse=True)[1], np.unique(b, return_inverse=True)[1]
    n = len(a)
    M = np.zeros((la.max() + 1, lb.max() + 1))
    np.add.at(M, (la, lb), 1)
    sum_ij = (M ** 2).sum()
    sum_a = (M.sum(1) ** 2).sum()
    sum_b = (M.sum(0) ** 2).sum()
    exp = sum_a * sum_b / (n * (n - 1))
    maxv = (sum_a + sum_b) / 2
    return (sum_ij - exp) / (maxv - exp) if maxv > exp else 1.0


def _stability(Ztr, seed):
    """Mean ARI between best-node assignments of 5 quick maps."""
    A = []
    for i in range(5):
        W = train_map(Ztr, 999983 * seed + i, 8, passes=50)
        A.append(dist(Ztr, W).argmin(1))
    aris = [_ari(A[i], A[j]) for i in range(5) for j in range(i + 1, 5)]
    return float(np.mean(aris))


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    s = _stability(Ztr, seed)
    maps = int(np.clip(20 + round(30 * (1 - s)), 10, 50))
    return vote_links(Ztr, Zte, seed, maps=maps, size=8, passes=100)