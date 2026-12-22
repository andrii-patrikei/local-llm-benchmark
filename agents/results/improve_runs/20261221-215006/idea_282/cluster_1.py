import numpy as np
from movement_lab import lattice, RRandom, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    G = lattice(size)
    r0 = float(np.quantile(G, 2 / 3))
    clip = float(np.sqrt(Ztr.var(0, ddof=1).mean()))
    sigma = 0.01 * (Ztr.max(0) - Ztr.min(0))          # 1% of each feature's range
    a0, a1 = 0.05, 0.01
    rng = np.random.default_rng(1000 * seed + 7)
    Gm = np.ascontiguousarray(G)
    Ws, picks = [], []
    for i in range(maps):
        r = RRandom(1000 * seed + i)
        Ws.append(Ztr[[r.below(len(Ztr)) for _ in range(len(G))]])
        picks.append((len(Ztr) * r.runif(passes * len(Ztr))).astype(np.int64))
    Ws = np.ascontiguousarray(np.stack(Ws))
    picks = np.stack(picks)
    S = passes * len(Ztr)
    for s in range(S):                                 # 30 maps trained in lockstep
        f = s / S
        rad = r0 * (1 - f)
        rad = rad if rad >= 1 else 0.5
        a = a0 - (a0 - a1) * f
        e = Ztr[picks[:, s]][:, None, :] - Ws
        b = np.abs(e).sum(2).argmin(1)
        near = Gm[b] <= rad
        Ws += a * np.where(near[:, :, None], np.clip(e, -clip, clip), 0.0)
        if (s + 1) % len(Ztr) == 0:                    # after every pass: noisy prototypes
            Ws += rng.normal(0.0, sigma, Ws.shape)
    S_co = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = Ws[i]
        a_, b_ = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a_, minlength=len(G)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S_co += Q[np.ix_(a_, a_)] / maps
        T += Q[np.ix_(b_, a_)] / maps
    w, U, d = top_vectors(S_co, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
