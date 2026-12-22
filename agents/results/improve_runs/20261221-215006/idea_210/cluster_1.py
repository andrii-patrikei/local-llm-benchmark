import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed, thr=0.1, maps=30, size=8, passes=100):
    """vote_links plus a second-node rescue for test segments whose best and second-best
    prototype are close: such a row follows the node with more training votes."""
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        Dtr, Dte = dist(Ztr, W), dist(Zte, W)
        a = Dtr.argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps                 # training side unchanged
        two = np.argsort(Dte, 1)[:, :2]
        n = len(Zte)
        rows = np.arange(n)
        d1, d2 = Dte[rows, two[:, 0]], Dte[rows, two[:, 1]]
        cnt = np.bincount(a, minlength=len(W))       # training votes per node
        pick = np.where(cnt[two[:, 1]] > cnt[two[:, 0]], two[:, 1], two[:, 0])
        b = two[:, 0]
        amb = (d2 - d1) < thr * d1
        b[amb] = pick[amb]
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
