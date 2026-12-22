import numpy as np
from movement_lab import vote_links, dist


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte0 = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Zte, Ztr, False)                      # test x train, Euclidean, clipped space
    groups = sorted(set(gtr.tolist()))
    out = np.zeros(len(Zte), int)
    for j in range(len(Zte)):
        d = D[j]
        best = []
        for g in groups:
            idx = np.where(gtr == g)[0]
            if len(idx) == 0:
                continue
            take = min(10, len(idx))
            near = np.sort(d[idx])[:take]
            trim = max(1, int(round(0.2 * take))) if take > 1 else 0
            best.append((near[:take - trim].mean(), g))
        best.sort()
        m = best[0][0]
        tied = [g for s, g in best if s == m]
        out[j] = gte0[j] if gte0[j] in tied else min(tied)
    return gtr, out