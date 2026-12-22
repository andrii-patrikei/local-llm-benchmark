import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    lab, gte = vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
    n = len(Zte)
    cur = gte.copy()
    accepted = False
    for _ in range(6):
        Mtr = np.zeros((7, Ztr.shape[1]))
        for g in range(7):
            m = lab == g
            Mtr[g] = np.median(Ztr[m], axis=0) if m.any() else np.median(Ztr, axis=0)
        C = np.abs(Zte[:, None, :] - Mtr[None]).sum(2)
        best = C.argmin(1)
        cmin = C[np.arange(n), best]
        c0 = C[np.arange(n), cur]
        counts = np.bincount(cur, minlength=7)
        new = np.where(c0 > 1.35 * cmin, best, cur)
        new = np.where(counts[new] > 0, new, cur)
        changed = int((new != cur).sum())
        cur = new
        if changed < 0.02 * n:
            accepted = True
            break
    if not accepted:
        return lab, gte
    return lab, cur