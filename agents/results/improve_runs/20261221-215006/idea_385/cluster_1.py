import numpy as np
from movement_lab import vote_links, spectral_7


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    lab_tr, _ = spectral_7(Ztr, Zte, seed)
    n = len(Ztr)
    total_pairs = n * (n - 1) / 2
    idxs = [np.where(lab_tr == g)[0] for g in np.unique(lab_tr)]
    within_pairs = sum(len(ix) * (len(ix) - 1) / 2 for ix in idxs)
    w = np.zeros(Ztr.shape[1])
    for j in range(Ztr.shape[1]):
        col = Ztr[:, j]
        M = np.abs(col[:, None] - col[None, :])
        total = M.sum() / 2
        wsum = sum(M[np.ix_(ix, ix)].sum() / 2 for ix in idxs)
        between_mean = (total - wsum) / (total_pairs - within_pairs)
        within_mean = wsum / within_pairs if within_pairs > 0 else 1e-9
        w[j] = between_mean / max(within_mean, 1e-9)
    weights = w * len(w) / w.sum()
    return vote_links(Ztr * weights, Zte * weights, seed, maps=30, size=8, passes=100)