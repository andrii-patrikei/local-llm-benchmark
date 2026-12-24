import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    Ws, a_tr, b_tr, cs = [], [], [], []
    for i in range(maps):
        s = 1000 * seed + i
        W200 = train_map(Ztr, s, size, passes=passes)
        W400 = train_map(Ztr, s, size, passes=400)
        a200 = dist(Ztr, W200).argmin(1)
        a400 = dist(Ztr, W400).argmin(1)
        cs.append(float(np.mean(a200 == a400)))
        Ws.append(W200)
        a_tr.append(a200)
        b_tr.append(dist(Zte, W200).argmin(1))
    w = np.array(cs) ** 2
    w = w / w.sum()
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W, a, b = Ws[i], a_tr[i], b_tr[i]
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += w[i] * Q[np.ix_(a, a)]
        T += w[i] * Q[np.ix_(b, a)]
    wv, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / wv)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
