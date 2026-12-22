import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def _ensemble(Ztr, Zte, seed, maps=30, size=8, passes=100):
    """Same voting as vote_links, but also returns the ensemble similarity S."""
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return S, lab, gte


def _repair(S, lab, thr=0.05, minsize=3):
    """One conservative pass: move a row only if the best other group's mean similarity
    exceeds its current group's by more than thr and that group has >= minsize rows."""
    n, G = len(lab), GROUPS
    cnt = np.bincount(lab, minlength=G).astype(float)
    sums = S.copy()
    sums[np.arange(n), lab] -= np.diag(S)          # exclude self-similarity
    means = np.stack([sums[:, lab == g].sum(1) / np.maximum(cnt[g] - (lab == g), 1)
                      for g in range(G)], 1)
    cur = means[np.arange(n), lab]
    other = means.copy()
    other[np.arange(n), lab] = -np.inf
    best = other.argmax(1)
    move = (means[np.arange(n), best] - cur > thr) & (cnt[best] >= minsize)
    new = lab.copy()
    new[move] = best[move]
    return new


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, lab, gte = _ensemble(Ztr, Zte, seed, maps=30, size=8, passes=100)
    lab = _repair(S, lab)
    return lab, gte