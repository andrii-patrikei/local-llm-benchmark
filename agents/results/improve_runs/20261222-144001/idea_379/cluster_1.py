import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    Uu = unit_rows(U)
    lab, _ = kmeans(Uu, GROUPS, seed)
    # group-level co-assignment weights from the averaged S matrix (training rows)
    B = np.zeros((GROUPS, GROUPS))
    np.add.at(B, (lab[:, None], lab[None, :]), S)
    tot = B.sum(1)
    bridge = None
    for g in range(GROUPS):
        if tot[g] <= 0:
            continue
        row = B[g].copy()
        row[g] = -1
        h = int(row.argmax())
        if row[h] > 0.4 * tot[g]:
            bridge = (g, h)
            break
    if bridge is not None:
        g, h = bridge
        lab6 = lab.copy()
        lab6[lab6 == h] = g
        uniq = {v: i for i, v in enumerate(sorted(set(lab6.tolist())))}
        lab6 = np.array([uniq[v] for v in lab6])
        lab, _ = kmeans(Uu, 6, seed)
        big = int(np.bincount(lab, minlength=6).argmax())
        idx = np.where(lab == big)[0]
        sub, _ = kmeans(Uu[idx], 2, seed + 1)
        final = lab.copy()
        final[idx[sub == 1]] = 6
        centres = np.stack([Uu[final == j].mean(0) if (final == j).any() else Uu[idx[0]]
                            for j in range(7)])
    else:
        final = lab
        centres = np.stack([Uu[final == j].mean(0) if (final == j).any() else Uu[0]
                            for j in range(GROUPS)])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return final, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
