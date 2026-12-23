import numpy as np
from movement_lab import dist, kmeans, links, top_vectors, train_map, unit_rows

GROUPS, SMALL, VECTORS = 7, 28, 20


def votes(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.ascontiguousarray(Ztr), np.ascontiguousarray(Zte)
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


def cut(S, T, seed, k=SMALL, vectors=VECTORS, spectrum=None):
    """k groups of the training rows by spectral clustering, new rows go to the nearest centre."""
    w, U, d = top_vectors(S, vectors) if spectrum is None else spectrum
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


def units(Z, lab, ridge=0.01):
    """(A, w): directions in units of the scatter inside the groups, and their weights."""
    m = np.stack([Z[lab == g].mean(0) for g in range(lab.max() + 1)])
    P = (Z - m[lab]).T @ (Z - m[lab]) / (len(Z) - len(m))
    v, V = np.linalg.eigh(P + ridge * np.trace(P) / len(P) * np.eye(len(P)))
    H = V / np.sqrt(v)
    r, R = np.linalg.eigh(H.T @ np.cov(Z.T) @ H)
    return H @ R, np.sqrt(np.maximum(0, 1 - 1 / np.maximum(r, 1e-9)))


def many_cuts(S, T, Y, seed, runs=25, sizes=(16, 20, 24, 28, 32, 36, 40)):
    """Cut and merge many times; the run that agrees best with the others gives the numbers
    of the groups, every row takes the number it gets most often."""
    spectrum = top_vectors(S, VECTORS)
    train, new = [], []
    for j in range(runs):
        a, b = cut(S, T, 100 * seed + j, k=sizes[j % len(sizes)], spectrum=spectrum)
        final = merge(Y, a)
        train.append(final[a])
        new.append(final[b])
    together = [g[:, None] == g[None] for g in train]
    agree = [sum((p == q).mean() for j, q in enumerate(together) if j != i) for i, p in enumerate(together)]
    ref = train[int(np.argmax(agree))]
    count_tr, count_te = np.zeros((len(train[0]), GROUPS)), np.zeros((len(new[0]), GROUPS))
    for g, h in zip(train, new):
        shared = np.zeros((GROUPS, GROUPS))
        np.add.at(shared, (g, ref), 1)
        name = shared.argmax(1)
        count_tr[np.arange(len(g)), name[g]] += 1
        count_te[np.arange(len(h)), name[h]] += 1
    return count_tr.argmax(1), count_te.argmax(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = votes(Ztr, Zte, seed)
    a, _ = cut(S, T, seed)
    A, w = units(Ztr, merge(Ztr, a)[a])
    Ytr, Yte = Ztr @ A, np.stack([z @ A for z in Zte])
    for scale in (1.0, w):
        s, t = votes(Ytr * scale, Yte * scale, seed, maps=10)
        S, T = S + s, T + t
    return many_cuts(S, T, Ytr, seed)
