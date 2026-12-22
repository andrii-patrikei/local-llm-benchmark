import numpy as np
from movement_lab import train_map, links, top_vectors, kmeans, unit_rows, dist, GROUPS

MAPS, SIZE, PASSES = 20, 7, 200


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    Bte = np.zeros((MAPS, len(Zte)), int)
    Btr = np.zeros((MAPS, len(Ztr)), int)
    for i in range(MAPS):
        W = train_map(Ztr, 1000 * seed + i, SIZE, passes=PASSES)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        Btr[i], Bte[i] = a, b
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / MAPS
        T += Q[np.ix_(b, a)] / MAPS
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

    # nearest-prototype tiebreak: per map, the group of each node is the majority group
    # of the training rows it holds; a test row whose assigned group is supported by
    # fewer than 40% of the maps' best nodes is moved to the majority-best-node group
    # (ties: the larger training group, then the lower index)
    nodegrp = np.full((MAPS, SIZE * SIZE), -1)
    for i in range(MAPS):
        cnt = np.zeros((GROUPS, SIZE * SIZE))
        np.add.at(cnt, (lab, Btr[i]), 1)
        used = cnt.sum(0) > 0
        nodegrp[i][used] = cnt[:, used].argmax(0)
    gnode = nodegrp[np.arange(MAPS)[:, None], Bte]
    frac = (gnode == gte[None, :]).sum(0) / MAPS
    low = np.where(frac < 0.4)[0]
    gsize = np.bincount(lab, minlength=GROUPS).astype(float)
    for r in low:
        gn = gnode[:, r]
        gn = gn[gn >= 0]
        if len(gn) == 0:
            continue
        counts = np.bincount(gn, minlength=GROUPS)
        cand = np.flatnonzero(counts == counts.max())
        gte[r] = cand[np.argmax(gsize[cand])]
    return lab, gte