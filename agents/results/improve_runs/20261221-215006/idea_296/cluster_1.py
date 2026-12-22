import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed, k=15):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    lab, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    n = len(Ztr)
    kk = min(k, n)
    if kk < 3:
        return lab, gte
    D = np.abs(Ztr[:, None, :] - Zte[None, :, :]).sum(2)          # (n_tr, n_te)
    order = np.argsort(D, axis=0, kind="stable")[:kk]
    out = np.array(gte, copy=True)
    gmax = int(lab.max()) + 1
    for j in range(len(Zte)):
        nb = order[:, j]
        g = lab[nb]
        counts = np.bincount(g, minlength=gmax)
        cand = np.flatnonzero(counts == counts.max())
        if len(cand) == 1:
            out[j] = cand[0]
        else:
            w = np.exp(-D[nb, j])
            ws = np.array([w[g == c].sum() for c in cand])
            out[j] = cand[ws.argmax()]
    return lab, out
