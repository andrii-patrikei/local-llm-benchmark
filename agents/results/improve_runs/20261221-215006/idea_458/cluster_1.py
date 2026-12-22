import numpy as np
from movement_lab import vote_links, dist


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    gtr = np.asarray(gtr).copy()
    MIN = 30
    while True:
        groups = sorted(set(gtr.tolist()))
        sizes = {g: int((gtr == g).sum()) for g in groups}
        small = [g for g in groups if sizes[g] < MIN]
        if not small or len(groups) <= 2:
            break
        s = min(small, key=lambda g: sizes[g])
        idx_s = np.where(gtr == s)[0]
        best, best_g = None, None
        for g in groups:
            if g == s:
                continue
            med = float(np.median(dist(Ztr[idx_s], Ztr[gtr == g], manhattan=True)))
            if best is None or med < best:
                best, best_g = med, g
        gtr[gtr == s] = best_g
    D = dist(Zte, Ztr, manhattan=True)
    gte = gtr[D.argmin(1)]
    uniq = {v: i for i, v in enumerate(sorted(set(gtr.tolist())))}
    return np.array([uniq[v] for v in gtr]), np.array([uniq[v] for v in gte])