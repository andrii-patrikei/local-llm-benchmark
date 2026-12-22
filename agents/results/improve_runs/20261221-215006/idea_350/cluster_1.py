import numpy as np
from movement_lab import train_map, links, dist, pam, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    S, T = np.zeros((n, n)), np.zeros((m, n))
    for i in range(30):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        T += Q[np.ix_(b, a)] / 30
    lab = pam(1.0 - S, GROUPS)
    reps = np.zeros(GROUPS, int)
    for g in range(GROUPS):
        idx = np.where(lab == g)[0]
        reps[g] = idx[0] if len(idx) == 0 else idx[S[np.ix_(idx, idx)].sum(1).argmax()]
    return lab, T[:, reps].argmax(1)