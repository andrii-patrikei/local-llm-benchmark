import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, pam, GROUPS

MAPS, SIZE, PASSES = 30, 8, 100


def cluster(Ztr, Zte, seed):
    """Consensus co-association read with PAM; test rows to the group centroids
    of the spectral embedding defined by those PAM groups."""
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(MAPS):
        W = train_map(Ztr, 1000 * seed + i, SIZE, passes=PASSES)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        ds = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / ds[:, None] / ds
        S += Q[np.ix_(a, a)] / MAPS
        T += Q[np.ix_(b, a)] / MAPS
    lab = pam(1 - S, GROUPS)                      # seven training groups, medoid reading
    w, U, dv = top_vectors(S, GROUPS)
    V_ = unit_rows(U)
    centres = np.stack([V_[lab == j].mean(0) if (lab == j).any() else V_[j % len(V_)]
                        for j in range(GROUPS)])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dv @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)