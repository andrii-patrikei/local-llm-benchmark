import numpy as np
from movement_lab import vote_links, unit_rows


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte_original = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    
    Utr = unit_rows(Ztr)
    Ute = unit_rows(Zte)
    
    n_groups = max(gtr.max(), gte_original.max()) + 1
    centroids = np.zeros((n_groups, Utr.shape[1]))
    for g in range(n_groups):
        mask = gtr == g
        if mask.sum() > 0:
            centroids[g] = Utr[mask].mean(axis=0)
            norm = np.linalg.norm(centroids[g])
            if norm > 1e-10:
                centroids[g] /= norm
    
    cosine_sim = Ute @ centroids.T
    gte_new = cosine_sim.argmax(axis=1)
    
    return gtr, gte_new