import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, _ = kmeans(unit_rows(U), GROUPS, seed)
    # kernel k-means iterations on the co-association matrix S
    for _ in range(10):
        means = np.full((GROUPS, len(S)), -np.inf)
        for g in range(GROUPS):
            m = lab == g
            if m.any():
                means[g] = S[:, m].mean(1)
        new = means.argmax(0)
        # recompute group medoids (most central row of each group)
        meds = []
        for g in range(GROUPS):
            idx = np.where(lab == g)[0]
            meds.append(idx[means[g][idx].argmax()] if len(idx) else -1)
        # keep seven groups: reseed an emptied group with the least typical row
        for g in range(GROUPS):
            if not (new == g).any():
                best = means.max(0)
                cand = np.where(np.isfinite(best))[0]
                if len(cand):
                    new[cand[best[cand].argmin()]] = g
        if np.array_equal(new, lab):
            break
        lab = new
    # test rows placed by the same group similarities in T
    tg = np.zeros(len(Zte), int)
    for i in range(len(Zte)):
        means = np.full(GROUPS, -np.inf)
        for g in range(GROUPS):
            m = lab == g
            if m.any():
                means[g] = T[i, m].mean()
        tg[i] = means.argmax()
    return lab, tg