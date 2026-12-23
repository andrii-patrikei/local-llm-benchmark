import numpy as np
from movement_lab import dist, kmeans, links, top_vectors, train_map, unit_rows

GROUPS, SMALL, VECTORS = 7, 28, 20


def votes(Ztr, Zte, seed, maps=20, size=7, passes=200):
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
    w, U, d = top_vectors(S, vectors)
    lab, centres = kmeans(unit_rows(U), k, seed, starts=10)
    used = np.unique(lab)                                             # no empty groups
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return np.searchsorted(used, lab), ((V[:, None] - centres[used][None]) ** 2).sum(2).argmin(1)


def merge(Z, lab, k=GROUPS, ridge=0.1):
    G = lab.max() + 1
    member = [[g] for g in range(G)]
    n = np.bincount(lab).astype(float)
    m = np.stack([Z[lab == g].mean(0) for g in range(G)])
    inside = (Z - m[lab]).T @ (Z - m[lab])
    while len(n) > k:
        P = inside / (len(Z) - len(n))
        P = P + ridge * np.trace(P) / len(P) * np.eye(len(P))
        a, b = np.triu_indices(len(n), 1)
        e, h = m[a] - m[b], n[a] * n[b] / (n[a] + n[b])
        i = (h * (e @ np.linalg.inv(P) * e).sum(1)).argmin()
        a, b, e, h = a[i], b[i], e[i], h[i]
        inside = inside + h * np.outer(e, e)
        m[a], n[a] = (n[a] * m[a] + n[b] * m[b]) / (n[a] + n[b]), n[a] + n[b]
        m, n = np.delete(m, b, 0), np.delete(n, b)
        member[a] += member.pop(b)
    final = np.zeros(G, int)
    for g, small in enumerate(member):
        final[small] = g
    return final


def fluctuation_axes(X, lab, ridge=0.01):
    """Matrix A: X @ A are coordinates in units of the fluctuation inside the groups lab,
    each shrunk by the share of its variance that is only fluctuation."""
    G = lab.max() + 1
    m = np.stack([X[lab == g].mean(0) for g in range(G)])
    E = X - m[lab]
    P = E.T @ E / (len(X) - G)
    P = P + ridge * np.trace(P) / len(P) * np.eye(len(P))
    L = np.linalg.cholesky(P)
    R = np.linalg.solve(L, np.linalg.solve(L, np.cov(X.T)).T)
    r, Q = np.linalg.eigh((R + R.T) / 2)
    V = np.linalg.solve(L.T, Q)
    return V * np.sqrt(np.maximum(0, 1 - 1 / np.maximum(r, 1e-12)))


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    a, _ = cut(*votes(Ztr, Zte, seed), seed)
    A = fluctuation_axes(Ztr, merge(Ztr, a, k=12)[a])
    Ytr = np.ascontiguousarray(Ztr @ A)
    Yte = np.stack([z @ A for z in Zte])                              # one row at a time
    a, b = cut(*votes(Ytr, Yte, seed), seed)
    final = merge(Ytr, a)
    return final[a], final[b]
