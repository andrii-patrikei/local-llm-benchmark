"""Cut many small groups out of the votes of the maps, then merge them to seven.

The votes are the same as in vote_links (20 robust 7x7 maps, 200 passes). New is only the cut:
k-means makes 28 small groups (four times as many as needed) in the space of the 20 leading
vectors. After that the two groups that are cheapest to join are merged again and again until
7 are left. The cost of a merge is Ward's cost, but with distances in units of the scatter
inside the groups, so that a weighted sum of features that tells two groups apart counts."""
import numpy as np
from movement_lab import dist, kmeans, links, top_vectors, train_map, unit_rows

GROUPS, SMALL, VECTORS = 7, 28, 20


def votes(Ztr, Zte, seed, maps=20, size=7, passes=200):
    """S: how much the maps link two training rows, T: a new row and a training row."""
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T


def cut(S, T, seed, k=SMALL, vectors=VECTORS):
    """k groups of the training rows by spectral clustering, new rows go to the nearest centre."""
    w, U, d = top_vectors(S, vectors)
    lab, centres = kmeans(unit_rows(U), k, seed, starts=10)
    used = np.unique(lab)                                             # no empty groups
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return np.searchsorted(used, lab), ((V[:, None] - centres[used][None]) ** 2).sum(2).argmin(1)


def merge(Z, lab, k=GROUPS, ridge=0.1):
    """Joins the cheapest pair of groups of the rows Z until k are left. Returns the final
    group of every small group."""
    G = lab.max() + 1
    member = [[g] for g in range(G)]
    n = np.bincount(lab).astype(float)
    m = np.stack([Z[lab == g].mean(0) for g in range(G)])
    inside = (Z - m[lab]).T @ (Z - m[lab])                            # scatter inside all groups
    while len(n) > k:
        P = inside / (len(Z) - len(n))
        P = P + ridge * np.trace(P) / len(P) * np.eye(len(P))
        a, b = np.triu_indices(len(n), 1)
        e, h = m[a] - m[b], n[a] * n[b] / (n[a] + n[b])
        i = (h * (e * e).sum(1)).argmin()                              # plain distance, not in units of the scatter
        a, b, e, h = a[i], b[i], e[i], h[i]
        inside = inside + h * np.outer(e, e)                          # scatter that the merge adds
        m[a], n[a] = (n[a] * m[a] + n[b] * m[b]) / (n[a] + n[b]), n[a] + n[b]
        m, n = np.delete(m, b, 0), np.delete(n, b)
        member[a] += member.pop(b)
    final = np.zeros(G, int)
    for g, small in enumerate(member):
        final[small] = g
    return final


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    a, b = cut(*votes(Ztr, Zte, seed), seed)
    final = merge(Ztr, a)
    return final[a], final[b]
