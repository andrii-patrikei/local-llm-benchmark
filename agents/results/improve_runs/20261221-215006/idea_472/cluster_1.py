import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    maps = 30
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a = np.abs(Ztr[:, None, :] - W[None]).sum(2).argmin(1)
        b = np.abs(Zte[:, None, :] - W[None]).sum(2).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    sizes = np.array([np.sum(lab == g) for g in range(GROUPS)])
    nz = sizes[sizes > 0]
    med = float(np.median(nz)) if len(nz) else 1.0
    fg = np.array([(med / max(s, 1)) ** 0.3 for s in sizes])
    S2 = S.copy()
    for g in range(GROUPS):
        idx = np.where(lab == g)[0]
        if len(idx):
            S2[np.ix_(idx, idx)] *= fg[g]
    w2, U2, d2 = top_vectors(S2, GROUPS)
    lab2, centres2 = kmeans(unit_rows(U2), GROUPS, seed)
    V2 = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d2 @ U2 / w2)
    gte2 = ((V2[:, None] - centres2[None]) ** 2).sum(2).argmin(1)
    return lab2, gte2