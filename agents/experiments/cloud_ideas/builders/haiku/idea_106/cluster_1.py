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
        i = (h * (e @ np.linalg.inv(P) * e).sum(1)).argmin()
        a, b, e, h = a[i], b[i], e[i], h[i]
        inside = inside + h * np.outer(e, e)                          # scatter that the merge adds
        m[a], n[a] = (n[a] * m[a] + n[b] * m[b]) / (n[a] + n[b]), n[a] + n[b]
        m, n = np.delete(m, b, 0), np.delete(n, b)
        member[a] += member.pop(b)
    final = np.zeros(G, int)
    for g, small in enumerate(member):
        final[small] = g
    return final


# new: replay the groups into a linear discriminant --------------------------------------
def fit_lda(Z, cur, M_old, G=GROUPS, minrows=10, ridge=0.1):
    """Means, inverse pooled covariance and log shares of the current groups. A group with
    fewer than minrows rows keeps its old mean."""
    n = np.bincount(cur, minlength=G).astype(float)
    M = M_old.copy()
    for k in range(G):
        if n[k] >= minrows:
            M[k] = Z[cur == k].mean(0)
    R = Z - M[cur]
    P = R.T @ R / max(len(Z) - G, 1)
    P = P + ridge * np.trace(P) / len(P) * np.eye(len(P))
    Pi = np.linalg.inv(P)
    logp = np.log(np.maximum(n, 1) / n.sum())
    return M, Pi, logp


def lda_labels(X, M, Pi, logp):
    """Group with the highest linear score m' Pi x - 0.5 m' Pi m + log p."""
    return (X @ Pi @ M.T - 0.5 * np.sum((M @ Pi) * M, 1) + logp).argmax(1)


def replay(Z, Zt, g, iters=20, G=GROUPS):
    M = np.stack([Z[g == k].mean(0) if (g == k).any() else np.zeros(Z.shape[1]) for k in range(G)])
    cur = g.copy()
    for _ in range(iters):
        M, Pi, logp = fit_lda(Z, cur, M, G)
        new = lda_labels(Z, M, Pi, logp)
        if np.array_equal(new, cur):
            break
        cur = new
    M, Pi, logp = fit_lda(Z, cur, M, G)
    return lda_labels(Z, M, Pi, logp), lda_labels(Zt, M, Pi, logp)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    a, b = cut(*votes(Ztr, Zte, seed), seed)
    final = merge(Ztr, a)
    g_tr, g_te = final[a], final[b]
    return replay(Ztr, Zte, g_tr)


if __name__ == "__main__":
    import time
    from movement_lab import score
    t0 = time.time()
    print(score(cluster, sets=("rqa",), seeds=(1,)), "time", round(time.time() - t0, 1))
    Xtr = np.random.default_rng(0).normal(size=(200, 27))
    g1, g2 = cluster(Xtr, Xtr[:20], 1)
    print("groups", sorted(set(g1.tolist())), sorted(set(g2.tolist())))
