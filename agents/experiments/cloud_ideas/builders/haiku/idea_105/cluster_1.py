import numpy as np
from movement_lab import dist, train_map, links, top_vectors, unit_rows, kmeans

K_SMALL = 14
G_FINAL = 7


def _vote(Ztr, Zte, seed, maps=20, size=7, passes=200, K=K_SMALL):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, K)
    lab, centres = kmeans(unit_rows(U), K, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    te = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, te, centres


def _merge(X, lab, G=G_FINAL):
    """Merge small groups (rows of X, clipped features) until G are left. Returns small id -> final id."""
    groups = {g: np.where(lab == g)[0] for g in np.unique(lab)}
    members = {g: [g] for g in groups}
    p = X.shape[1]
    while len(groups) > G:
        N = sum(len(r) for r in groups.values())
        means, Ss = {}, {}
        for g, r in groups.items():
            Xg = X[r]
            m = Xg.mean(0)
            D = Xg - m
            means[g], Ss[g] = m, D.T @ D
        Pw = sum(Ss.values()) / max(N - len(groups), 1)
        P = Pw + 0.1 * np.mean(np.diag(Pw)) * np.eye(p)
        best = (np.inf, None, None)
        keys = list(groups)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = keys[i], keys[j]
                na, nb = len(groups[a]), len(groups[b])
                Cab = (Ss[a] + Ss[b] + 50 * P) / (na + nb + 50)
                dm = means[a] - means[b]
                c = na * nb / (na + nb) * dm @ np.linalg.solve(Cab, dm)
                if c < best[0]:
                    best = (c, a, b)
        _, a, b = best
        groups[a] = np.concatenate([groups[a], groups.pop(b)])
        members[a] += members.pop(b)
    out = {}
    for k, ms in enumerate(members.values()):
        for m in ms:
            out[m] = k
    return out


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    lab, te, centres = _vote(Ztr, Zte, seed)
    mp = _merge(Ztr, lab)
    present = np.array(sorted(mp))
    gtr = np.array([mp[l] for l in lab])
    # test rows: a centre with no training row is replaced by the nearest centre that has one
    te_map = {}
    for t in np.unique(te):
        if t in mp:
            te_map[t] = mp[t]
        else:
            near = present[((centres[present] - centres[t]) ** 2).sum(1).argmin()]
            te_map[t] = mp[near]
    gte = np.array([te_map[t] for t in te])
    return gtr, gte


if __name__ == "__main__":
    import time
    from movement_lab import score
    t0 = time.time()
    print(score(cluster, sets=("rqa",), seeds=(1,)), "time", round(time.time() - t0, 1))
    Xtr = np.random.default_rng(0).normal(size=(200, 27))
    g1, g2 = cluster(Xtr, Xtr[:20], 1)
    print("groups", sorted(set(g1)), sorted(set(g2)))
