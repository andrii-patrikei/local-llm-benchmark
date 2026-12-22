import numpy as np
from movement_lab import vote_links, kmeans, unit_rows


def cluster(Ztr, Zte, seed):
    """Two-level plan: after the 7-group cut, split training groups that have
    boundary-zone members into two sub-groups (2-means on raw rows) and use
    the finer centroid set only to re-place test rows in the boundary zone.
    The boundary threshold comes from training margins only, so a test row's
    group never depends on other test rows."""
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

    U, T = unit_rows(Ztr), unit_rows(Zte)
    groups = np.unique(gtr)
    C = np.stack([U[gtr == g].mean(0) for g in groups])
    gidx = np.searchsorted(groups, gtr)
    tidx = np.searchsorted(groups, gte)

    def margin(rows, idx):
        d = ((rows[:, None] - C[None]) ** 2).sum(2)
        ri = np.arange(len(rows))
        own = d[ri, idx].copy()
        d[ri, idx] = np.inf
        return np.sqrt(d.min(1)) - np.sqrt(own)

    mtr, mte = margin(U, gidx), margin(T, tidx)
    thr = np.quantile(mtr, 0.25)
    btr, bte = mtr <= thr, mte <= thr

    cand_c, parent = [], []
    for j, g in enumerate(groups):
        rows = np.where(gtr == g)[0]
        if len(rows) >= 4 and btr[rows].any():
            lab2, _ = kmeans(Ztr[rows], 2, seed)
            if (lab2 == 0).any() and (lab2 == 1).any():
                for s in (0, 1):
                    cand_c.append(U[rows[lab2 == s]].mean(0))
                    parent.append(g)
        cand_c.append(C[j])
        parent.append(g)
    cand_c = np.stack(cand_c)
    parent = np.asarray(parent)

    gte_new = gte.copy()
    if bte.any():
        d = ((T[bte][:, None] - cand_c[None]) ** 2).sum(2)
        gte_new[bte] = parent[d.argmin(1)]
    return gtr, gte_new
