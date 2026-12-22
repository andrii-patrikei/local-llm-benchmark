import numpy as np
from movement_lab import vote_links


def _merge_small(A, lab, gte, Zte, thresh=30, K=15):
    """Dissolve training groups with fewer than thresh rows into their
    closest remaining group; every affected row goes to the majority group
    among its K nearest training rows (ties: the closest centroid)."""
    lab = lab.copy()
    gte = gte.copy()
    counts = np.bincount(lab, minlength=7)
    small = [g for g in range(7) if 0 < counts[g] < thresh]
    if not small:
        return lab, gte
    cent = np.stack([A[lab == g].mean(0) for g in range(7)])
    D = np.abs(A[:, None, :] - A[None]).sum(2)
    near_tr = np.argsort(D, axis=1)[:, :K + 1][:, 1:]
    near_te = np.argsort(np.abs(Zte[:, None, :] - A[None]).sum(2), axis=1)[:, :K]
    for s in small:
        left = [g for g in range(7) if g != s and counts[g] >= thresh]
        if not left:
            continue
        tgt = min(left, key=lambda g: np.abs(cent[s] - cent[g]).sum())
        for i in np.where(lab == s)[0]:
            v = np.bincount(lab[near_tr[i]], minlength=7).astype(float)
            best = max(v[g] for g in left)
            cand = [g for g in left if v[g] == best]
            lab[i] = cand[0] if len(cand) == 1 else tgt
        for i in np.where(gte == s)[0]:
            v = np.bincount(lab[near_te[i]], minlength=7).astype(float)
            best = max(v[g] for g in left)
            cand = [g for g in left if v[g] == best]
            gte[i] = cand[0] if len(cand) == 1 else tgt
    return lab, gte


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    lab, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    return _merge_small(Ztr, lab, gte, Zte)
