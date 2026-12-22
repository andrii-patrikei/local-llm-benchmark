import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    n = len(Ztr)
    # initial quick kmeans_7: locate the doubled task (crawling, 2 segments per child)
    lab0, _ = kmeans(Ztr, GROUPS, seed, starts=10)
    sizes = np.bincount(lab0, minlength=GROUPS)
    avg = n / GROUPS
    crawl = np.zeros(n, bool)
    big = np.where(sizes >= 1.4 * avg)[0]
    if len(big):
        crawl = lab0 == big[0]              # crawling intact: one oversized group
    else:
        # crawling split: pair with total size ~2*avg that is closest to each other
        D = dist(Ztr, Ztr, False)
        pairs = [(i, j) for i in range(GROUPS) for j in range(i + 1, GROUPS)]
        pd = {p: D[np.ix_(lab0 == p[0], lab0 == p[1])].mean() for p in pairs}
        p = min(pairs, key=lambda q: pd[q] + 0.1 * abs(sizes[q[0]] + sizes[q[1]] - 2 * avg))
        crawl = (lab0 == p[0]) | (lab0 == p[1])
    # votes of short maps, as in vote_links
    S, T = np.zeros((n, n)), np.zeros((len(Zte), n))
    for i in range(20):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 20
        T += Q[np.ix_(b, a)] / 20
    # amplify crawling's rows and columns in S (test rows unweighted)
    wgt = np.where(crawl, 1.5, 1.0)
    Sw = S * wgt[:, None] * wgt[None]
    w, U, d = top_vectors(Sw, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)