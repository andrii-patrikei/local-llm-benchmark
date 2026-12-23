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


def cut(S, seed, k=SMALL, vectors=VECTORS):
    w, U, d = top_vectors(S, vectors)
    lab = kmeans(unit_rows(U), k, seed, starts=10)[0]
    return np.unique(lab, return_inverse=True)[1]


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


def replay(X, lab, rounds=20, least=10, ridge=0.1):
    """Linear discriminant learned from the groups, repeated. Returns the labels of the rows
    and the weights and offsets of the last scores."""
    G = lab.max() + 1
    m = np.stack([X[lab == g].mean(0) for g in range(G)])
    for _ in range(rounds):
        n = np.bincount(lab, minlength=G)
        for g in range(G):
            if n[g] >= least:
                m[g] = X[lab == g].mean(0)
        E = X - m[lab]
        P = E.T @ E / (len(X) - G)
        P = P + ridge * np.trace(P) / len(P) * np.eye(len(P))
        A = np.linalg.solve(P, m.T).T
        c = -0.5 * (A * m).sum(1) + np.log(np.maximum(n, 1) / len(X))
        new = (X @ A.T + c).argmax(1)
        same = np.array_equal(new, lab)
        lab = new
        if same:
            break
    return lab, A, c


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = votes(Ztr, Zte, seed)
    a = cut(S, seed)
    lab, A, c = replay(Ztr, merge(Ztr, a)[a])
    # one row at a time, so that no result depends on the other test rows
    return lab, np.array([int((A @ x + c).argmax()) for x in Zte])
