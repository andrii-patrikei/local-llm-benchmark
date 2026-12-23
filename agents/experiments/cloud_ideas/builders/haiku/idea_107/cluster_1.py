"""Current best, first round stopped at 12 groups; then the directions of the fluctuation
inside those groups (generalised eigenproblem T v = r P v) are the coordinates of a second
round of maps, cut and merge to 7."""
import numpy as np
from movement_lab import dist, kmeans, links, top_vectors, train_map, unit_rows

GROUPS, SMALL, VECTORS = 7, 28, 20
MID = 12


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
    used = np.unique(lab)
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


def directions(Z, g, ridge=0.01):
    """Coordinates y = sqrt(max(0, 1 - 1/r)) * v'z, with T v = r P v and v'Pv = 1.
    P: pooled scatter inside the groups g (plus ridge), T: covariance of all rows Z."""
    Zc = Z - Z.mean(0)
    T = Zc.T @ Zc / (len(Z) - 1)
    R = Z - np.stack([Z[g == k].mean(0) if (g == k).any() else Z.mean(0) for k in range(g.max() + 1)])[g]
    P = R.T @ R / max(len(Z) - (g.max() + 1), 1)
    P = P + ridge * np.mean(np.diag(P)) * np.eye(len(P))
    L = np.linalg.cholesky(P)
    Li = np.linalg.inv(L)
    r, u = np.linalg.eigh(Li @ T @ Li.T)
    V = Li.T @ u                                   # v = L^-T u gives v'Pv = u'u = 1
    s = np.sqrt(np.maximum(0.0, 1 - 1 / np.maximum(r, 1e-12)))
    return V * s                                   # map: z -> z @ (V * s)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    a, b = cut(*votes(Ztr, Zte, seed), seed)
    g12 = merge(Ztr, a, k=MID)[a]
    D = directions(Ztr, g12)
    Ytr, Yte = Ztr @ D, Zte @ D
    a2, b2 = cut(*votes(Ytr, Yte, seed), seed)
    final = merge(Ytr, a2)
    return final[a2], final[b2]


if __name__ == "__main__":
    import time
    from movement_lab import score
    t0 = time.time()
    print(score(cluster, sets=("rqa",), seeds=(1,)), "time", round(time.time() - t0, 1))
    Xtr = np.random.default_rng(0).normal(size=(200, 27))
    g1, g2 = cluster(Xtr, Xtr[:20], 1)
    print("groups", sorted(set(g1.tolist())), sorted(set(g2.tolist())))
