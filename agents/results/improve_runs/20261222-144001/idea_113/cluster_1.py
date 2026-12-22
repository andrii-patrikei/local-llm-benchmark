import numpy as np
import itertools
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
    gtr = np.asarray(gtr).copy()
    gte = np.asarray(gte).copy()
    labels = sorted(set(gtr.tolist()))
    cent = {l: Ztr[gtr == l].mean(0) for l in labels}
    sizes = {l: int((gtr == l).sum()) for l in labels}
    # candidate pairs: combined size > 100, ranked by Manhattan centroid distance
    cand = sorted((np.abs(cent[i] - cent[j]).sum(), i, j)
                  for i, j in itertools.combinations(labels, 2)
                  if sizes[i] + sizes[j] > 100)
    if cand:
        _, i, j = cand[0]                      # merge the closest such pair
        gtr = np.where(gtr == j, i, gtr)
        keep = [l for l in labels if l != j]
        newc = np.stack([Ztr[gtr == l].mean(0) for l in keep])
        idx = np.abs(Zte[:, None, :] - newc[None]).sum(2).argmin(1)
        gte = np.array([keep[k] for k in idx])
        remap = {l: k for k, l in enumerate(sorted(set(gtr.tolist()) | set(gte.tolist())))}
        gtr = np.array([remap[v] for v in gtr])
        gte = np.array([remap[v] for v in gte])
    return gtr, gte