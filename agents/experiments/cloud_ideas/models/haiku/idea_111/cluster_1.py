import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans

MAPS, SIZE, PASSES, GROUPS = 20, 7, 200, 7


def _match(la, lb, k):
    """Greedy matching of the groups of lb to those of la by largest overlap."""
    M = np.zeros((k, k))
    np.add.at(M, (la, lb), 1)
    mapping = np.full(k, -1)
    M = M.copy()
    for _ in range(k):
        i, j = np.unravel_index(M.argmax(), M.shape)
        mapping[j] = i                      # group j of run B corresponds to group i of run A
        M[i, :] = -1
        M[:, j] = -1
    return mapping


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    SA, SB = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(MAPS):
        W = train_map(Ztr, 1000 * seed + i, SIZE, passes=PASSES)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        part = Q[np.ix_(a, a)] / (MAPS // 2)
        if i < MAPS // 2:
            SA += part
        else:
            SB += part
        T += Q[np.ix_(b, a)] / MAPS
    S = (SA + SB) / 2                       # same as the full vote of vote_links

    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)

    # two independent halves give their own groupings of the training rows
    _, UA, _ = top_vectors(SA, GROUPS)
    labA, _ = kmeans(unit_rows(UA), GROUPS, seed)
    _, UB, _ = top_vectors(SB, GROUPS)
    labB, _ = kmeans(unit_rows(UB), GROUPS, seed)
    mapping = _match(labA, labB, GROUPS)    # run B group -> run A group
    agreed = mapping[labB] == labA

    Ub = unit_rows(U)
    cen = centres.copy()
    for k in range(GROUPS):
        sel = agreed & (lab == k)
        if sel.any():
            cen[k] = Ub[sel].mean(0)

    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - cen[None]) ** 2).sum(2).argmin(1)
